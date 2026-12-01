//! Coin-locker player pseudonymization, nickname normalization, and JSONL writers.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use nc2000_engine::battle::PokemonSet;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub struct Pseudonymizer {
    salt: String,
}

impl Pseudonymizer {
    pub fn new(salt: impl Into<String>) -> Self {
        let s = salt.into();
        let salt = if s.trim().is_empty() {
            "nc2000-default-salt".to_string()
        } else {
            s
        };
        Self { salt }
    }

    /// Stable, non-reversible-at-a-glance player token `p_<12hex>`.
    /// Normalizes ASCII case & outer whitespace so `Foo`, ` foo `, `FOO` map identically.
    pub fn token(&self, raw_name: &str) -> String {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            return "p_unknown".to_string();
        }
        let canonical: String = trimmed
            .chars()
            .filter(|c| !c.is_whitespace())
            .flat_map(|c| c.to_lowercase())
            .collect();
        let mut h = Sha256::new();
        h.update(self.salt.as_bytes());
        h.update(b":");
        h.update(canonical.as_bytes());
        let digest = h.finalize();
        let mut out = String::with_capacity(14);
        out.push_str("p_");
        for b in &digest[..6] {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Tokenize a PS player name using PS `toID` canonicalization (alphanumeric lowercase).
    pub fn ps_token(&self, raw_name: &str) -> String {
        let id: String = raw_name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if id.is_empty() {
            self.token(raw_name)
        } else {
            self.token(&id)
        }
    }

    /// Redact known raw names from arbitrary text (e.g. Castle HTML anomaly snippets).
    pub fn redact_text(&self, text: &str, names: &[&str]) -> String {
        let mut out = text.to_string();
        for &raw in names {
            let trimmed = raw.trim();
            if trimmed.len() >= 2 {
                let tok = self.token(trimmed);
                out = out.replace(trimmed, &tok);
            }
        }
        out
    }
}

/// Normalize nicknames on `PokemonSet`s so saved teams never carry custom nicknames.
pub fn normalize_set_nicknames(sets: &[PokemonSet]) -> Vec<PokemonSet> {
    sets.iter()
        .map(|s| {
            let mut c = s.clone();
            c.name = c.species.clone();
            c
        })
        .collect()
}

/// Sanitize a PS `|request|` JSON object for logging:
/// - Replace `side.name` with player token
/// - Replace custom nicknames in `side.pokemon[].ident` with the species name from `details`
pub fn sanitize_ps_request(req: &Value, pseudo: &Pseudonymizer) -> Value {
    let mut out = req.clone();
    if let Some(side) = out.get_mut("side").and_then(Value::as_object_mut) {
        if let Some(name) = side.get("name").and_then(Value::as_str) {
            let tok = pseudo.ps_token(name);
            side.insert("name".to_string(), Value::String(tok));
        }
        if let Some(mons) = side.get_mut("pokemon").and_then(Value::as_array_mut) {
            for mon in mons {
                if let Some(obj) = mon.as_object_mut() {
                    let species = obj
                        .get("details")
                        .and_then(Value::as_str)
                        .and_then(|d| d.split(',').next())
                        .map(str::trim)
                        .unwrap_or("")
                        .to_string();
                    if !species.is_empty() {
                        if let Some(ident) = obj.get("ident").and_then(Value::as_str) {
                            if let Some((prefix, _)) = ident.split_once(':') {
                                obj.insert(
                                    "ident".to_string(),
                                    Value::String(format!("{prefix}: {species}")),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Tracks nickname -> species mapping per side (`p1a` / `p2a`) for PS protocol log sanitization.
#[derive(Default, Debug, Clone)]
pub struct PsProtocolSanitizer {
    /// `(side_prefix e.g. "p1", nickname)` -> canonical species name
    nick_to_species: HashMap<(String, String), String>,
    /// raw player names seen -> token
    player_tokens: HashMap<String, String>,
}

impl PsProtocolSanitizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sanitize a single PS battle protocol line for logging.
    /// Returns `None` if the line is non-battle noise/chat that must not be logged.
    pub fn sanitize_line(&mut self, line: &str, pseudo: &Pseudonymizer) -> Option<String> {
        if !line.starts_with('|') {
            return None;
        }
        let parts: Vec<&str> = line.split('|').collect();
        let cmd = *parts.get(1).unwrap_or(&"");
        match cmd {
            // Strip chat, join/leave, raw/html, non-battle lines
            "" | "c" | "c:" | "chat" | "j" | "J" | "l" | "L" | "n" | "N" | "join" | "leave"
            | "name" | "raw" | "html" | "uhtml" | "uhtmlchange" | "inactive" | "inactiveoff"
            | "debug" | "seed" | "title" | "init" | "deinit" | "bigerror" | "nc2000openteam"
            | "nc2000botauth" => return None,
            "player" => {
                // |player|p1|NAME|AVATAR|RATING
                let side = *parts.get(2).unwrap_or(&"");
                let raw_name = *parts.get(3).unwrap_or(&"");
                if raw_name.is_empty() {
                    return Some(format!("|player|{side}|"));
                }
                let tok = pseudo.ps_token(raw_name);
                self.player_tokens.insert(raw_name.to_string(), tok.clone());
                return Some(format!("|player|{side}|{tok}||"));
            }
            "win" => {
                let raw_name = *parts.get(2).unwrap_or(&"");
                let tok = self
                    .player_tokens
                    .get(raw_name)
                    .cloned()
                    .unwrap_or_else(|| pseudo.ps_token(raw_name));
                return Some(format!("|win|{tok}"));
            }
            "switch" | "drag" | "replace" => {
                // |switch|p1a: Nick|Species, L55, M|100/100
                if let (Some(ident), Some(details)) = (parts.get(2), parts.get(3)) {
                    let species = details.split(',').next().unwrap_or("").trim();
                    if let Some((slot, nick)) = ident.split_once(": ") {
                        let side_key = slot.get(..2).unwrap_or(slot).to_string();
                        if !species.is_empty() {
                            self.nick_to_species
                                .insert((side_key, nick.to_string()), species.to_string());
                        }
                    }
                }
            }
            _ => {}
        }

        // Rewrite any `p1a: Nick` / `p2a: Nick` / `[of] p1a: Nick` occurrences to canonical species.
        let mut rebuilt: Vec<String> = Vec::with_capacity(parts.len());
        for (i, &seg) in parts.iter().enumerate() {
            if i >= 2 {
                rebuilt.push(self.rewrite_segment(seg));
            } else {
                rebuilt.push(seg.to_string());
            }
        }
        Some(rebuilt.join("|"))
    }

    fn rewrite_segment(&self, seg: &str) -> String {
        if let Some(rest) = seg.strip_prefix("[of] ") {
            return format!("[of] {}", self.rewrite_ident(rest));
        }
        self.rewrite_ident(seg)
    }

    fn rewrite_ident(&self, seg: &str) -> String {
        if let Some((slot, nick)) = seg.split_once(": ") {
            if slot.starts_with("p1") || slot.starts_with("p2") {
                let side_key = slot.get(..2).unwrap_or(slot).to_string();
                if let Some(species) = self.nick_to_species.get(&(side_key, nick.to_string())) {
                    return format!("{slot}: {species}");
                }
            }
        }
        seg.to_string()
    }
}

/// Append a single JSON value as one line to `path`, creating parent directories as needed.
pub fn append_jsonl(path: &Path, row: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let mut line = serde_json::to_string(row).map_err(|e| format!("serialize jsonl: {e}"))?;
    line.push('\n');
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    f.write_all(line.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(())
}

/// Write a JSON document atomically (`file.tmp` -> rename).
pub fn write_json_atomic(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let body = serde_json::to_string_pretty(value).map_err(|e| format!("serialize json: {e}"))?;
    fs::write(&tmp, format!("{body}\n"))
        .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(())
}
