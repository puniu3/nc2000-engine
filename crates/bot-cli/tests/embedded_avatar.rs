use nc2000_bot_cli::assets::{
    base64_encode, bot_avatar_data_uri, bot_avatar_sha256, EMBEDDED_BOT_AVATAR_PNG,
};
use sha2::{Digest, Sha256};

fn decode_base64(encoded: &str) -> Vec<u8> {
    let digits = encoded.trim_end_matches('=');
    let padding = encoded.len() - digits.len();
    assert_eq!(encoded.len() % 4, 0);
    assert!(padding <= 2);

    let mut bytes = Vec::new();
    let mut bits = 0;
    let mut buffer = 0u16;
    for digit in digits.bytes() {
        let value = match digit {
            b'A'..=b'Z' => digit - b'A',
            b'a'..=b'z' => digit - b'a' + 26,
            b'0'..=b'9' => digit - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("invalid Base64 digit: {digit}"),
        };
        buffer = (buffer << 6) | u16::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    assert_eq!(bits, padding * 2);
    assert_eq!(buffer, 0, "nonzero padding bits");
    bytes
}

#[test]
fn base64_uses_the_standard_alphabet_and_canonical_padding() {
    for (input, expected) in [
        (b"".as_slice(), ""),
        (b"f", "Zg=="),
        (b"fo", "Zm8="),
        (b"foo", "Zm9v"),
        (b"foob", "Zm9vYg=="),
        (b"fooba", "Zm9vYmE="),
        (b"foobar", "Zm9vYmFy"),
        (&[0xfb, 0xff, 0xef], "+//v"),
    ] {
        assert_eq!(base64_encode(input), expected);
    }
    let all_bytes: Vec<u8> = (0..=255).collect();
    for bytes in [all_bytes.as_slice(), &all_bytes[..255], &all_bytes[..254]] {
        assert_eq!(decode_base64(&base64_encode(bytes)), bytes);
    }
}

#[test]
fn discord_avatar_uri_and_fingerprint_identify_the_embedded_png_bytes() {
    let encoded = bot_avatar_data_uri()
        .strip_prefix("data:image/png;base64,")
        .expect("Discord avatar should use a PNG data URI");
    let png = decode_base64(encoded);
    assert_eq!(png, EMBEDDED_BOT_AVATAR_PNG);
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(&png[12..16], b"IHDR");
    assert!(png.ends_with(b"\0\0\0\0IEND\xaeB`\x82"));
    assert_eq!(bot_avatar_sha256(), format!("{:x}", Sha256::digest(&png)));
}
