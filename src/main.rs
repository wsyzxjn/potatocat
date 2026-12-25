mod backend;
mod config;
mod error;
mod ir;
mod protocol;
mod server;
mod store;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use crate::backend::BackendRegistry;
use crate::backend::claude_code::ClaudeCodeBackend;
use crate::backend::claude_code::mcp_helper::run_mcp_helper;
use crate::config::Config;

#[derive(Parser)]
#[command(
    name = "potatocat",
    version,
    about = "Lightweight multi-protocol AI gateway"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Serve {
        #[arg(short, long)]
        config: Option<PathBuf>,
    },
    Check {
        #[arg(short, long)]
        config: Option<PathBuf>,
    },
    McpHelper {
        socket: PathBuf,
        tools: PathBuf,
        listed: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::McpHelper {
            socket,
            tools,
            listed,
        } => match run_mcp_helper(socket, tools, listed) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("mcp-helper error: {err}");
                ExitCode::FAILURE
            }
        },
        Commands::Check { config } => match Config::load(config.as_deref()) {
            Ok(cfg) => {
                println!("listen: {}", cfg.server.listen);
                println!("state_dir: {}", cfg.store.state_dir.display());
                println!("claude_code.enabled: {}", cfg.claude_code.enabled);
                println!("claude_code.binary: {}", cfg.claude_code.binary.display());
                println!(
                    "claude_code.max_concurrent: {}",
                    cfg.claude_code.max_concurrent
                );
                if cfg.claude_code.enabled
                    && cfg.claude_code.binary.is_absolute()
                    && !cfg.claude_code.binary.exists()
                {
                    eprintln!(
                        "warning: claude binary not found at {}",
                        cfg.claude_code.binary.display()
                    );
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("config error: {err}");
                ExitCode::FAILURE
            }
        },
        Commands::Serve { config } => {
            tracing_subscriber::fmt()
                .with_env_filter(
                    EnvFilter::try_from_default_env()
                        .unwrap_or_else(|_| EnvFilter::new("potatocat=info")),
                )
                .init();

            let cfg = match Config::load(config.as_deref()) {
                Ok(loaded) => loaded,
                Err(err) => {
                    eprintln!("config error: {err}");
                    return ExitCode::FAILURE;
                }
            };

            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .worker_threads(2)
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("runtime init error: {err}");
                    return ExitCode::FAILURE;
                }
            };

            let result = runtime.block_on(async move {
                let mut registry = BackendRegistry::new();
                if cfg.claude_code.enabled {
                    registry.register(ClaudeCodeBackend::new(
                        cfg.claude_code.clone(),
                        &cfg.store.state_dir,
                    ));
                }
                server::serve(cfg, registry).await
            });

            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("server error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}
