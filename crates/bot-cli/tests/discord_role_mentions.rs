use nc2000_bot_cli::discord::{
    is_challenge_mention, is_challenge_mention_with_roles, BotRoleCache,
};
use serde_json::{json, Value};

const BOT: &str = "42";
const ROLE: &str = "73";
const GUILD: &str = "51";

fn managed_role(id: &str, owner: &str) -> Value {
    json!({"id": id, "managed": true, "tags": {"bot_id": owner}})
}

fn role_message() -> Value {
    json!({"guild_id": GUILD, "author": {"id": "19"}, "mentions": [], "mention_roles": [ROLE]})
}

fn matches(cache: &BotRoleCache, msg: &Value) -> bool {
    let roles = cache.roles_for_guild(msg["guild_id"].as_str());
    is_challenge_mention_with_roles(msg, BOT, &roles)
}

fn populated_cache() -> BotRoleCache {
    let mut cache = BotRoleCache::default();
    cache.apply_guild_create(
        &json!({"id": GUILD, "roles": [managed_role(ROLE, BOT)]}),
        BOT,
    );
    cache
}

#[test]
fn role_events_and_snapshots_revoke_previous_matches() {
    let mut cache = populated_cache();
    let msg = role_message();
    assert!(matches(&cache, &msg));
    cache.apply_guild_role_upsert(
        &json!({"guild_id": GUILD, "role": managed_role(ROLE, "99")}),
        BOT,
    );
    assert!(!matches(&cache, &msg));
    cache.apply_guild_role_upsert(
        &json!({"guild_id": GUILD, "role": managed_role(ROLE, BOT)}),
        BOT,
    );
    assert!(matches(&cache, &msg));
    cache.apply_guild_role_delete(&json!({"guild_id": GUILD, "role_id": ROLE}));
    assert!(!matches(&cache, &msg));
    cache.apply_guild_roles(GUILD, &[managed_role(ROLE, BOT)], BOT);
    assert!(matches(&cache, &msg));
    cache.apply_guild_create(&json!({"id": GUILD, "roles": []}), BOT);
    assert!(!matches(&cache, &msg));
}

#[test]
fn unavailable_then_available_replaces_roles_and_leaving_forgets_guild() {
    let mut cache = populated_cache();
    cache.apply_guild_delete(&json!({"id": GUILD, "unavailable": true}));
    assert!(matches(&cache, &role_message()));
    cache.apply_guild_create(
        &json!({"id": GUILD, "roles": [managed_role("88", BOT)]}),
        BOT,
    );
    let mut msg = role_message();
    assert!(!matches(&cache, &msg));
    msg["mention_roles"] = json!(["88"]);
    assert!(matches(&cache, &msg));
    cache.apply_guild_delete(&json!({"id": GUILD}));
    assert!(!matches(&cache, &msg));
    assert!(!cache.has_guild(GUILD));
}

#[test]
fn unrelated_guild_quoted_roles_and_bot_authors_are_ignored() {
    let cache = populated_cache();
    let mut msg = role_message();
    msg["guild_id"] = json!("90");
    assert!(!matches(&cache, &msg));
    msg["guild_id"] = json!(GUILD);
    msg["content"] = json!(format!("`<@&{ROLE}>`"));
    msg["mention_roles"] = json!([]);
    assert!(!matches(&cache, &msg));
    msg["mention_roles"] = json!([ROLE]);
    msg["author"]["bot"] = json!(true);
    assert!(!matches(&cache, &msg));
    msg["author"] = json!({"id": BOT});
    assert!(!matches(&cache, &msg));
}

#[test]
fn guildless_content_fallback_does_not_import_cached_guild_roles() {
    let cache = populated_cache();
    let msg = json!({"author": {"id": "19"}, "content": format!("<@&{ROLE}>")});
    assert!(!matches(&cache, &msg));
}

#[test]
fn partial_message_preserves_legacy_direct_mention_fallback() {
    let mut msg = json!({"author": {"id": "19"}, "content": format!("<@!{BOT}>")});
    assert!(is_challenge_mention(&msg, BOT));
    msg["mention_roles"] = json!([]);
    assert!(is_challenge_mention(&msg, BOT));
    msg["mentions"] = json!([]);
    assert!(!is_challenge_mention(&msg, BOT));
}
