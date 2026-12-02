use std::ffi::OsString;
use std::path::PathBuf;

use nc2000_bot_cli::{assets, selftest, supervisor};

const CONSUMER_USAGE: &str = "\
nc2000-bot — NC2000 自動更新・全自動運用ボット

使い方:
  ./nc2000-bot                   起動（自動更新・Discord/Castle・PS すべて自動稼働）
  ./nc2000-bot --config <PATH>   設定ファイルを明示指定して起動
  ./nc2000-bot --version         稼働バージョン情報を JSON 表示

初回起動時に設定ファイル (nc2000-bot.json) が無ければ自動でひな型を作成します。
サブコマンド（castle / ps / update 等）は不要です。";

fn main() {
    let raw_args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let res = dispatch(&raw_args);
    if let Err(err) = res {
        eprintln!("[nc2000-bot] error: {err}");
        std::process::exit(1);
    }
}

fn dispatch(raw_args: &[OsString]) -> Result<(), String> {
    let mut config_path: Option<PathBuf> = None;
    let mut internal_worker = false;
    let mut internal_check_config = false;
    let mut internal_selftest: Option<u32> = None;

    let mut i = 0usize;
    while i < raw_args.len() {
        let arg = raw_args[i].to_string_lossy();
        match arg.as_ref() {
            "-h" | "--help" => {
                println!("{CONSUMER_USAGE}");
                return Ok(());
            }
            "-V" | "--version" | "version" => {
                println!("{}", assets::version_info());
                return Ok(());
            }
            "--config" => {
                i += 1;
                let Some(p) = raw_args.get(i) else {
                    return Err("--config の後にファイルパスを指定してください".to_string());
                };
                config_path = Some(PathBuf::from(p));
            }
            "--internal-worker" => {
                internal_worker = true;
            }
            "--internal-check-config" => {
                internal_check_config = true;
            }
            "--internal-selftest" => {
                let mut iters = 256u32;
                if let Some(next) = raw_args.get(i + 1) {
                    if let Ok(parsed) = next.to_string_lossy().parse::<u32>() {
                        iters = parsed;
                        i += 1;
                    }
                }
                internal_selftest = Some(iters);
            }
            other => {
                eprintln!(
                    "[nc2000-bot] 不要な引数または旧サブコマンド `{other}` が指定されました。\n\
                     サブコマンド（castle / ps / update 等）は不要です。\n\
                     そのまま `./nc2000-bot` を実行してください（自動更新・Discord・PS すべて内蔵しています）。"
                );
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(iters) = internal_selftest {
        return selftest::run(iters);
    }

    if internal_check_config {
        let path = config_path.ok_or("--internal-check-config requires --config <PATH>")?;
        return supervisor::run_check_config(&path);
    }

    if internal_worker {
        let path = config_path.ok_or("--internal-worker requires --config <PATH>")?;
        return supervisor::run_worker(&path);
    }

    supervisor::run_supervisor(config_path, raw_args.to_vec())
}
