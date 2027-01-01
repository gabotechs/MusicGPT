use clap::Parser;
use music_gpt::cli::Args;

fn main() {
    let args = Args::parse();
    eprintln!("{args:#?}");
}
