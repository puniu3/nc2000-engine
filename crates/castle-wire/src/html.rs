//! Forgiving HTML structural tokenizer tailored to real Gym Leader's Castle (`PS.cgi`) HTML.
//!
//! Mandatory front-end invariants:
//! - Strips ALL `<!-- ... -->` comments (including unterminated `<!--` to EOF) before any parser runs.
//! - Handles omitted closing tags (`</td>`, `</option>`, `</form>`, `</p>`, `</tr>`).
//! - Handles known `PS.cgi` typos: `</>` (cell close), `</rt>` (row close), `Aaction=`, `Size= "8"`.
//! - Never uses cross-tag regexes over raw HTML.

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Token {
    StartTag {
        name: String,
        attrs: Vec<(String, Option<String>)>,
        self_closing: bool,
    },
    EndTag {
        name: String,
    },
    Text(String),
}

impl Token {
    pub fn attr<'a>(attrs: &'a [(String, Option<String>)], key: &str) -> Option<&'a str> {
        attrs.iter().find_map(|(k, v)| {
            if k.eq_ignore_ascii_case(key) {
                Some(v.as_deref().unwrap_or(""))
            } else {
                None
            }
        })
    }
}

/// Decode common HTML entities (`&nbsp;`, `&amp;`, `&lt;`, `&gt;`, `&quot;`, `&#...;`).
pub fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = bytes[i + 1..].iter().position(|&b| b == b';') {
                if semi_rel > 0 && semi_rel <= 12 {
                    let entity = &s[i + 1..i + 1 + semi_rel];
                    let replacement: Option<char> = match entity.to_ascii_lowercase().as_str() {
                        "nbsp" => Some(' '),
                        "amp" => Some('&'),
                        "lt" => Some('<'),
                        "gt" => Some('>'),
                        "quot" => Some('"'),
                        "apos" => Some('\''),
                        other => {
                            if let Some(hex) = other.strip_prefix("#x") {
                                u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
                            } else if let Some(dec) = other.strip_prefix('#') {
                                dec.parse::<u32>().ok().and_then(char::from_u32)
                            } else {
                                None
                            }
                        }
                    };
                    if let Some(ch) = replacement {
                        out.push(ch);
                        i += semi_rel + 2;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Lex raw HTML into comment-free structural tokens.
pub fn tokenize(html: &str) -> Vec<Token> {
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    let mut text_buf = String::new();

    let flush_text = |buf: &mut String, out: &mut Vec<Token>| {
        if !buf.is_empty() {
            out.push(Token::Text(decode_entities(buf)));
            buf.clear();
        }
    };

    while i < len {
        if bytes[i] == b'<' {
            // 1. HTML comment: `<!-- ... -->` (or unterminated `<!--` to EOF)
            if html[i..].starts_with("<!--") {
                flush_text(&mut text_buf, &mut tokens);
                if let Some(rel_end) = html[i + 4..].find("-->") {
                    i += 4 + rel_end + 3;
                } else {
                    i = len;
                }
                continue;
            }
            // 2. Declaration / PI: `<!...>` or `<?...>`
            if i + 1 < len && (bytes[i + 1] == b'!' || bytes[i + 1] == b'?') {
                flush_text(&mut text_buf, &mut tokens);
                if let Some(rel_end) = html[i + 2..].find('>') {
                    i += 2 + rel_end + 1;
                } else {
                    i = len;
                }
                continue;
            }
            // 3. End tag: `</...>` (including `</>` and `</rt>`)
            if i + 1 < len && bytes[i + 1] == b'/' {
                flush_text(&mut text_buf, &mut tokens);
                let mut k = i + 2;
                while k < len && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                let name_start = k;
                while k < len
                    && (bytes[k].is_ascii_alphanumeric() || matches!(bytes[k], b'-' | b'_' | b':'))
                {
                    k += 1;
                }
                let name = html[name_start..k].to_ascii_lowercase();
                if let Some(rel_end) = html[k..].find('>') {
                    i = k + rel_end + 1;
                } else {
                    i = len;
                }
                tokens.push(Token::EndTag { name });
                continue;
            }
            // 4. Start tag: `<tagName ...>`
            if i + 1 < len && bytes[i + 1].is_ascii_alphabetic() {
                flush_text(&mut text_buf, &mut tokens);
                let mut k = i + 1;
                let name_start = k;
                while k < len
                    && (bytes[k].is_ascii_alphanumeric() || matches!(bytes[k], b'-' | b'_' | b':'))
                {
                    k += 1;
                }
                let name = html[name_start..k].to_ascii_lowercase();
                let mut attrs = Vec::new();
                let mut self_closing = false;

                while k < len {
                    while k < len && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if k >= len {
                        break;
                    }
                    if bytes[k] == b'>' {
                        k += 1;
                        break;
                    }
                    if bytes[k] == b'/' {
                        self_closing = true;
                        k += 1;
                        continue;
                    }
                    // Attribute name
                    let attr_start = k;
                    while k < len
                        && !bytes[k].is_ascii_whitespace()
                        && !matches!(bytes[k], b'=' | b'>' | b'/')
                    {
                        k += 1;
                    }
                    if k == attr_start {
                        k += 1;
                        continue;
                    }
                    let attr_name = html[attr_start..k].to_ascii_lowercase();
                    while k < len && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    let attr_val = if k < len && bytes[k] == b'=' {
                        k += 1;
                        while k < len && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < len && (bytes[k] == b'"' || bytes[k] == b'\'') {
                            let quote = bytes[k];
                            k += 1;
                            let val_start = k;
                            while k < len && bytes[k] != quote {
                                k += 1;
                            }
                            let raw_val = &html[val_start..k];
                            if k < len {
                                k += 1;
                            }
                            Some(decode_entities(raw_val))
                        } else {
                            let val_start = k;
                            while k < len && !bytes[k].is_ascii_whitespace() && bytes[k] != b'>' {
                                k += 1;
                            }
                            Some(decode_entities(&html[val_start..k]))
                        }
                    } else {
                        None
                    };
                    attrs.push((attr_name, attr_val));
                }
                i = k;
                tokens.push(Token::StartTag {
                    name,
                    attrs,
                    self_closing,
                });
                continue;
            }
        }
        let ch = html[i..].chars().next().unwrap();
        text_buf.push(ch);
        i += ch.len_utf8();
    }
    flush_text(&mut text_buf, &mut tokens);
    tokens
}

pub fn plain_text(tokens: &[Token]) -> String {
    let mut out = String::new();
    for t in tokens {
        if let Token::Text(s) = t {
            out.push_str(s);
        }
    }
    out
}

pub fn extract_title(tokens: &[Token]) -> String {
    let mut in_title = false;
    let mut buf = String::new();
    for t in tokens {
        match t {
            Token::StartTag { name, .. } if name == "title" => in_title = true,
            Token::EndTag { name } if name == "title" || name == "head" => {
                if in_title {
                    break;
                }
            }
            Token::Text(s) if in_title => buf.push_str(s),
            _ => {}
        }
    }
    buf.trim().to_string()
}

/// Extract `<h1>...</h1>` text and the cleaned body text immediately following `</h1>`
/// up to `<hr>`, `</body>`, or EOF.
pub fn extract_h1_and_after(tokens: &[Token]) -> Option<(String, String)> {
    let mut idx = 0usize;
    while idx < tokens.len() {
        if matches!(&tokens[idx], Token::StartTag { name, .. } if name == "h1") {
            idx += 1;
            let mut h1 = String::new();
            while idx < tokens.len() {
                match &tokens[idx] {
                    Token::EndTag { name } if name == "h1" => {
                        idx += 1;
                        break;
                    }
                    Token::Text(s) => h1.push_str(s),
                    _ => {}
                }
                idx += 1;
            }
            let mut after = String::new();
            while idx < tokens.len() {
                match &tokens[idx] {
                    Token::StartTag { name, .. } if name == "hr" => break,
                    Token::EndTag { name } if name == "body" => break,
                    Token::Text(s) => after.push_str(s),
                    _ => {}
                }
                idx += 1;
            }
            let cleaned_after = after.split_whitespace().collect::<Vec<_>>().join(" ");
            return Some((h1.trim().to_string(), cleaned_after));
        }
        idx += 1;
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontSpan {
    pub color: Option<String>,
    pub text: String,
}

/// Extract text inside individual `<font>...</font>` elements without ever crossing `</font>`.
pub fn extract_font_spans(tokens: &[Token]) -> Vec<FontSpan> {
    let mut stack: Vec<(Option<String>, String)> = Vec::new();
    let mut out = Vec::new();
    for t in tokens {
        match t {
            Token::StartTag { name, attrs, .. } if name == "font" => {
                let color = Token::attr(attrs, "color").map(|s| s.trim().to_ascii_lowercase());
                stack.push((color, String::new()));
            }
            Token::EndTag { name } if name == "font" => {
                if let Some((color, text)) = stack.pop() {
                    out.push(FontSpan { color, text });
                }
            }
            Token::Text(s) => {
                if let Some((_, buf)) = stack.last_mut() {
                    buf.push_str(s);
                }
            }
            _ => {}
        }
    }
    // Any unclosed `<font>` spans still close cleanly at EOF.
    while let Some((color, text)) = stack.pop() {
        out.push(FontSpan { color, text });
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkSpan {
    pub href: String,
    pub text: String,
}

pub fn extract_links(tokens: &[Token]) -> Vec<LinkSpan> {
    let mut out = Vec::new();
    let mut cur_href: Option<String> = None;
    let mut cur_text = String::new();
    for t in tokens {
        match t {
            Token::StartTag { name, attrs, .. } if name == "a" => {
                if let Some(href) = cur_href.take() {
                    out.push(LinkSpan {
                        href,
                        text: cur_text.trim().to_string(),
                    });
                    cur_text.clear();
                }
                cur_href = Some(Token::attr(attrs, "href").unwrap_or("").trim().to_string());
            }
            Token::EndTag { name } if name == "a" => {
                if let Some(href) = cur_href.take() {
                    out.push(LinkSpan {
                        href,
                        text: cur_text.trim().to_string(),
                    });
                    cur_text.clear();
                }
            }
            Token::Text(s) if cur_href.is_some() => cur_text.push_str(s),
            _ => {}
        }
    }
    if let Some(href) = cur_href {
        out.push(LinkSpan {
            href,
            text: cur_text.trim().to_string(),
        });
    }
    out
}

pub fn has_meta_refresh(tokens: &[Token]) -> bool {
    tokens.iter().any(|t| match t {
        Token::StartTag { name, attrs, .. } if name == "meta" => {
            Token::attr(attrs, "http-equiv")
                .is_some_and(|v| v.trim().eq_ignore_ascii_case("refresh"))
        }
        _ => false,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlInput {
    pub input_type: String,
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlOption {
    pub value: String,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlSelect {
    pub name: String,
    pub options: Vec<HtmlOption>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlForm {
    pub action: String,
    pub method: String,
    pub inputs: Vec<HtmlInput>,
    pub selects: Vec<HtmlSelect>,
}

impl HtmlForm {
    pub fn input_values(&self, target_name: &str) -> Vec<&str> {
        self.inputs
            .iter()
            .filter(|i| i.name.eq_ignore_ascii_case(target_name))
            .map(|i| i.value.as_str())
            .collect()
    }
}

/// Extract distinct `<form>` blocks (handles unclosed `</form>`, `Aaction=` typo, and bare controls).
pub fn extract_forms(tokens: &[Token]) -> Vec<HtmlForm> {
    let mut forms: Vec<HtmlForm> = Vec::new();
    let mut cur_form: Option<HtmlForm> = None;
    let mut cur_select: Option<HtmlSelect> = None;
    let mut cur_opt: Option<(String, String)> = None;

    let flush_opt = |opt: &mut Option<(String, String)>, sel: &mut Option<HtmlSelect>| {
        if let Some((val, lbl)) = opt.take() {
            if let Some(s) = sel.as_mut() {
                let label = lbl.split_whitespace().collect::<Vec<_>>().join(" ");
                s.options.push(HtmlOption { value: val, label });
            }
        }
    };
    let flush_select = |opt: &mut Option<(String, String)>,
                        sel: &mut Option<HtmlSelect>,
                        form: &mut Option<HtmlForm>| {
        flush_opt(opt, sel);
        if let Some(s) = sel.take() {
            let f = form.get_or_insert_with(|| HtmlForm {
                action: String::new(),
                method: String::new(),
                inputs: Vec::new(),
                selects: Vec::new(),
            });
            f.selects.push(s);
        }
    };
    let flush_form = |opt: &mut Option<(String, String)>,
                      sel: &mut Option<HtmlSelect>,
                      form: &mut Option<HtmlForm>,
                      out: &mut Vec<HtmlForm>| {
        flush_select(opt, sel, form);
        if let Some(f) = form.take() {
            out.push(f);
        }
    };

    for t in tokens {
        match t {
            Token::StartTag { name, attrs, .. } if name == "form" => {
                flush_form(&mut cur_opt, &mut cur_select, &mut cur_form, &mut forms);
                let action = Token::attr(attrs, "action")
                    .or_else(|| Token::attr(attrs, "aaction"))
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let method = Token::attr(attrs, "method")
                    .unwrap_or("GET")
                    .trim()
                    .to_ascii_uppercase();
                cur_form = Some(HtmlForm {
                    action,
                    method,
                    inputs: Vec::new(),
                    selects: Vec::new(),
                });
            }
            Token::EndTag { name } if name == "form" => {
                flush_form(&mut cur_opt, &mut cur_select, &mut cur_form, &mut forms);
            }
            Token::StartTag { name, attrs, .. } if name == "select" => {
                flush_select(&mut cur_opt, &mut cur_select, &mut cur_form);
                let sel_name = Token::attr(attrs, "name").unwrap_or("").trim().to_string();
                cur_select = Some(HtmlSelect {
                    name: sel_name,
                    options: Vec::new(),
                });
            }
            Token::EndTag { name } if name == "select" => {
                flush_select(&mut cur_opt, &mut cur_select, &mut cur_form);
            }
            Token::StartTag { name, attrs, .. } if name == "option" => {
                if cur_select.is_some() {
                    flush_opt(&mut cur_opt, &mut cur_select);
                    let val = Token::attr(attrs, "value").unwrap_or("").trim().to_string();
                    cur_opt = Some((val, String::new()));
                }
            }
            Token::EndTag { name } if name == "option" => {
                flush_opt(&mut cur_opt, &mut cur_select);
            }
            Token::StartTag { name, attrs, .. } if name == "input" => {
                flush_select(&mut cur_opt, &mut cur_select, &mut cur_form);
                let input_type = Token::attr(attrs, "type")
                    .unwrap_or("text")
                    .trim()
                    .to_ascii_lowercase();
                let input_name = Token::attr(attrs, "name").unwrap_or("").trim().to_string();
                let value = Token::attr(attrs, "value").unwrap_or("").trim().to_string();
                let f = cur_form.get_or_insert_with(|| HtmlForm {
                    action: String::new(),
                    method: String::new(),
                    inputs: Vec::new(),
                    selects: Vec::new(),
                });
                f.inputs.push(HtmlInput {
                    input_type,
                    name: input_name,
                    value,
                });
            }
            Token::StartTag { .. } | Token::EndTag { .. } => {
                // Per §4, an option label ends before the next tag.
                flush_opt(&mut cur_opt, &mut cur_select);
            }
            Token::Text(s) => {
                if cur_opt.is_some() {
                    if let Some(nl) = s.find(['\r', '\n']) {
                        if let Some((_, lbl)) = cur_opt.as_mut() {
                            lbl.push_str(&s[..nl]);
                        }
                        flush_opt(&mut cur_opt, &mut cur_select);
                    } else if let Some((_, lbl)) = cur_opt.as_mut() {
                        lbl.push_str(s);
                    }
                }
            }
        }
    }
    flush_form(&mut cur_opt, &mut cur_select, &mut cur_form, &mut forms);
    forms
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlCell {
    pub attrs: Vec<(String, Option<String>)>,
    pub tokens: Vec<Token>,
}

impl HtmlCell {
    pub fn attr(&self, key: &str) -> Option<&str> {
        Token::attr(&self.attrs, key)
    }

    pub fn text(&self) -> String {
        plain_text(&self.tokens)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlRow {
    pub cells: Vec<HtmlCell>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlTable {
    pub rows: Vec<HtmlRow>,
}

struct OpenTable {
    rows: Vec<HtmlRow>,
    cur_row: Option<HtmlRow>,
    cur_cell: Option<HtmlCell>,
}

impl OpenTable {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            cur_row: None,
            cur_cell: None,
        }
    }

    fn close_cell(&mut self) {
        if let Some(cell) = self.cur_cell.take() {
            let row = self.cur_row.get_or_insert_with(|| HtmlRow {
                cells: Vec::new(),
            });
            row.cells.push(cell);
        }
    }

    fn close_row(&mut self) {
        self.close_cell();
        if let Some(row) = self.cur_row.take() {
            if !row.cells.is_empty() {
                self.rows.push(row);
            }
        }
    }

    fn finish(mut self) -> HtmlTable {
        self.close_row();
        HtmlTable { rows: self.rows }
    }
}

/// Extract tables with strict implicit boundaries:
/// - `</td>` / `</th>` / `</>` close ONLY the active cell.
/// - `</tr>` / `</rt>` / `</table>` close active cell AND active row.
/// - Opening `<td` / `<th` closes prior cell; opening `<tr` closes prior row.
/// - Nested tables are isolated on a stack.
pub fn extract_tables(tokens: &[Token]) -> Vec<HtmlTable> {
    let mut completed = Vec::new();
    let mut stack: Vec<OpenTable> = Vec::new();

    for t in tokens {
        match t {
            Token::StartTag { name, .. } if name == "table" => {
                stack.push(OpenTable::new());
            }
            Token::EndTag { name } if name == "table" => {
                if let Some(tbl) = stack.pop() {
                    completed.push(tbl.finish());
                }
            }
            Token::StartTag { name, .. } if name == "tr" => {
                if stack.is_empty() {
                    stack.push(OpenTable::new());
                }
                let tbl = stack.last_mut().unwrap();
                tbl.close_row();
                tbl.cur_row = Some(HtmlRow { cells: Vec::new() });
            }
            Token::EndTag { name } if name == "tr" || name == "rt" => {
                if let Some(tbl) = stack.last_mut() {
                    tbl.close_row();
                }
            }
            Token::StartTag { name, attrs, .. } if name == "td" || name == "th" => {
                if stack.is_empty() {
                    stack.push(OpenTable::new());
                }
                let tbl = stack.last_mut().unwrap();
                tbl.close_cell();
                if tbl.cur_row.is_none() {
                    tbl.cur_row = Some(HtmlRow { cells: Vec::new() });
                }
                tbl.cur_cell = Some(HtmlCell {
                    attrs: attrs.clone(),
                    tokens: Vec::new(),
                });
            }
            Token::EndTag { name } if name == "td" || name == "th" || name.is_empty() => {
                if let Some(tbl) = stack.last_mut() {
                    tbl.close_cell();
                }
            }
            other => {
                if let Some(tbl) = stack.last_mut() {
                    if let Some(cell) = tbl.cur_cell.as_mut() {
                        cell.tokens.push(other.clone());
                    }
                }
            }
        }
    }
    while let Some(tbl) = stack.pop() {
        completed.push(tbl.finish());
    }
    completed
}

/// Extract `<tt>...</tt>` text spans inside a cell, or fall back to `<br>`-split lines.
pub fn extract_tt_or_br_lines(tokens: &[Token]) -> Vec<String> {
    let mut tt_lines = Vec::new();
    let mut in_tt = false;
    let mut buf = String::new();
    for t in tokens {
        match t {
            Token::StartTag { name, .. } if name == "tt" => {
                in_tt = true;
                buf.clear();
            }
            Token::EndTag { name } if name == "tt" => {
                if in_tt {
                    let line = buf.replace(['\r', '\n'], "").trim().to_string();
                    if !line.is_empty() {
                        tt_lines.push(line);
                    }
                    buf.clear();
                    in_tt = false;
                }
            }
            Token::Text(s) if in_tt => buf.push_str(s),
            _ => {}
        }
    }
    if in_tt {
        let line = buf.replace(['\r', '\n'], "").trim().to_string();
        if !line.is_empty() {
            tt_lines.push(line);
        }
    }
    if !tt_lines.is_empty() {
        return tt_lines;
    }

    // Fallback: split on `<br>`
    let mut lines = Vec::new();
    let mut cur = String::new();
    for t in tokens {
        match t {
            Token::StartTag { name, .. } if name == "br" => {
                let line = cur.replace(['\r', '\n'], "").trim().to_string();
                if !line.is_empty() {
                    lines.push(line);
                }
                cur.clear();
            }
            Token::Text(s) => cur.push_str(s),
            _ => {}
        }
    }
    let tail = cur.replace(['\r', '\n'], "").trim().to_string();
    if !tail.is_empty() {
        lines.push(tail);
    }
    lines
}

/// Split a token stream on `<hr>` tags.
pub fn split_hr_segments(tokens: &[Token]) -> Vec<Vec<Token>> {
    let mut segs = Vec::new();
    let mut cur = Vec::new();
    for t in tokens {
        if matches!(t, Token::StartTag { name, .. } if name == "hr") {
            segs.push(std::mem::take(&mut cur));
        } else {
            cur.push(t.clone());
        }
    }
    segs.push(cur);
    segs
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PLine {
    pub text: String,
    pub bolds: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PBlock {
    pub align: Option<String>,
    pub img_alts: Vec<String>,
    pub links: Vec<LinkSpan>,
    pub lines: Vec<PLine>,
}

/// Extract `<p ...>...</p>` blocks from a token slice, splitting inner lines on BOTH `<br>`
/// AND raw `\r?\n` (Trap 5) while tracking `<b>...</b>` spans and `<img alt="...">`.
pub fn extract_p_blocks(tokens: &[Token]) -> Vec<PBlock> {
    let mut blocks = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        if let Token::StartTag { name, attrs, .. } = &tokens[idx] {
            if name == "p" {
                let align = Token::attr(attrs, "align").map(|s| s.trim().to_ascii_lowercase());
                idx += 1;
                let start = idx;
                while idx < tokens.len() {
                    match &tokens[idx] {
                        Token::EndTag { name } if name == "p" => break,
                        Token::StartTag { name, .. } if name == "p" || name == "hr" => break,
                        _ => idx += 1,
                    }
                }
                let inner = &tokens[start..idx];
                if matches!(tokens.get(idx), Some(Token::EndTag { name }) if name == "p") {
                    idx += 1;
                }
                blocks.push(parse_p_inner(align, inner));
                continue;
            }
        }
        idx += 1;
    }
    blocks
}

fn parse_p_inner(align: Option<String>, inner: &[Token]) -> PBlock {
    let links = extract_links(inner);
    let mut img_alts = Vec::new();
    let mut lines = Vec::new();
    let mut cur_text = String::new();
    let mut cur_bolds: Vec<String> = Vec::new();
    let mut bold_depth = 0usize;
    let mut cur_bold_buf = String::new();

    let flush_bold = |buf: &mut String, bolds: &mut Vec<String>| {
        let s = buf.trim().to_string();
        if !s.is_empty() {
            bolds.push(s);
        }
        buf.clear();
    };
    let flush_line = |text: &mut String,
                      bolds: &mut Vec<String>,
                      bold_buf: &mut String,
                      bold_depth: usize,
                      out: &mut Vec<PLine>| {
        if bold_depth > 0 {
            flush_bold(bold_buf, bolds);
        }
        let t = text.trim().to_string();
        if !t.is_empty() {
            out.push(PLine {
                text: t,
                bolds: std::mem::take(bolds),
            });
        } else {
            bolds.clear();
        }
        text.clear();
    };

    for t in inner {
        match t {
            Token::StartTag { name, attrs, .. } if name == "img" => {
                if let Some(alt) = Token::attr(attrs, "alt") {
                    img_alts.push(alt.to_string());
                }
            }
            Token::StartTag { name, .. } if name == "br" => {
                flush_line(
                    &mut cur_text,
                    &mut cur_bolds,
                    &mut cur_bold_buf,
                    bold_depth,
                    &mut lines,
                );
            }
            Token::StartTag { name, .. } if name == "b" => {
                bold_depth += 1;
            }
            Token::EndTag { name } if name == "b" => {
                if bold_depth > 0 {
                    bold_depth -= 1;
                    if bold_depth == 0 {
                        flush_bold(&mut cur_bold_buf, &mut cur_bolds);
                    }
                }
            }
            Token::Text(s) => {
                let mut parts = s.split('\n').peekable();
                while let Some(part) = parts.next() {
                    let clean = part.trim_end_matches('\r');
                    cur_text.push_str(clean);
                    if bold_depth > 0 {
                        cur_bold_buf.push_str(clean);
                    }
                    if parts.peek().is_some() {
                        flush_line(
                            &mut cur_text,
                            &mut cur_bolds,
                            &mut cur_bold_buf,
                            bold_depth,
                            &mut lines,
                        );
                    }
                }
            }
            _ => {}
        }
    }
    flush_line(
        &mut cur_text,
        &mut cur_bolds,
        &mut cur_bold_buf,
        bold_depth,
        &mut lines,
    );

    PBlock {
        align,
        img_alts,
        links,
        lines,
    }
}
