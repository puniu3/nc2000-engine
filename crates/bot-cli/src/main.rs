use clap::{Parser, Subcommand};
use nc2000_bot_cli::{assets, castle, ps, selftest};

#[derive(Parser, Debug)]
#[command(
    name = "nc2000-bot",
    version,
    about = "Self-contained native Gym Leader's Castle & PS bot for Gen 2 NC2000"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Play on Gym Leader's Castle (PS.cgi / PDINPUT.cgi)
    Castle(castle::CastleArgs),
    /// Play on a Pokemon Showdown server over WebSocket
    Ps(ps::PsArgs),
    /// Run offline smoke verification and optional throughput benchmark
    SelfTest {
        /// Iterations for the preview throughput benchmark
        #[arg(long, default_value_t = 256)]
        bench_iters: u32,
    },
    /// Print build, epoch, and target metadata as JSON
    Version,
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Command::Castle(args) => castle::run(args),
        Command::Ps(args) => ps::run(args),
        Command::SelfTest { bench_iters } => selftest::run(bench_iters),
        Command::Version => {
            println!("{}", assets::version_info());
            Ok(())
        }
    };
    if let Err(err) = res {
        eprintln!("[nc2000-bot] error: {err}");
        std::process::exit(1);
    }
}
