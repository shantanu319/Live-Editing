use std::io::{self, IsTerminal, Read, Write};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use corrector_core::{Correction, Corrector};

const UNIGRAMS: &str = include_str!("../../../data/frequency_dictionary_en_82_765.txt");
const BIGRAMS: &str = include_str!("../../../data/frequency_bigramdictionary_en_243_342.txt");

#[derive(Debug, Parser)]
#[command(name = "live-editing", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Check {
        #[arg(long)]
        explain: bool,
        #[arg(value_name = "TEXT", num_args = 0..)]
        text: Vec<String>,
    },
    Suggest {
        token: String,
        #[arg(long)]
        previous: Option<String>,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let corrector = Corrector::from_frequency_text(UNIGRAMS, Some(BIGRAMS))?;
    match cli.command {
        Command::Check { explain, text } => check(&corrector, &text, explain)?,
        Command::Suggest { token, previous } => {
            suggest(&corrector, &token, previous.as_deref())?;
        }
    }
    Ok(())
}

fn check(corrector: &Corrector, arguments: &[String], explain: bool) -> Result<(), io::Error> {
    let from_stdin = arguments.is_empty();
    let input = if from_stdin {
        if io::stdin().is_terminal() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "provide text as arguments or pipe text on stdin",
            ));
        }
        let mut input = String::new();
        io::stdin().read_to_string(&mut input)?;
        input
    } else {
        arguments.join(" ")
    };

    let result = corrector.correct_text(&input);
    if explain {
        write_explanation(io::stderr().lock(), &result.corrections)?;
    }

    let mut stdout = io::stdout().lock();
    stdout.write_all(result.text.as_bytes())?;
    if !from_stdin {
        stdout.write_all(b"\n")?;
    }
    Ok(())
}

fn suggest(corrector: &Corrector, token: &str, previous: Option<&str>) -> Result<(), io::Error> {
    let mut stdout = io::stdout().lock();
    if let Some(correction) = corrector.correct_token(token, previous) {
        writeln!(
            stdout,
            "{}\t{:.3}",
            correction.replacement, correction.confidence
        )
    } else {
        writeln!(stdout, "{token}\tkeep")
    }
}

fn write_explanation(mut writer: impl Write, corrections: &[Correction]) -> Result<(), io::Error> {
    for correction in corrections {
        writeln!(
            writer,
            "{}..{}\t{} -> {}\t{:.3}",
            correction.start,
            correction.end,
            correction.original,
            correction.replacement,
            correction.confidence
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_text_and_explain_flag() {
        let cli = Cli::try_parse_from(["live-editing", "check", "--explain", "teh text"])
            .expect("CLI should parse");
        let Command::Check { explain, text } = cli.command else {
            panic!("expected check command");
        };
        assert!(explain);
        assert_eq!(text, ["teh text"]);
    }

    #[test]
    fn parses_context_for_suggestion() {
        let cli = Cli::try_parse_from(["live-editing", "suggest", "cke", "--previous", "birthday"])
            .expect("CLI should parse");
        let Command::Suggest { token, previous } = cli.command else {
            panic!("expected suggest command");
        };
        assert_eq!(token, "cke");
        assert_eq!(previous.as_deref(), Some("birthday"));
    }

    #[test]
    fn explanation_is_machine_readable() {
        let correction = Correction {
            start: 0,
            end: 3,
            original: "teh".to_owned(),
            replacement: "the".to_owned(),
            confidence: 0.95,
        };
        let mut output = Vec::new();
        write_explanation(&mut output, &[correction]).expect("write should succeed");
        assert_eq!(
            String::from_utf8(output).expect("output should be UTF-8"),
            "0..3\tteh -> the\t0.950\n"
        );
    }
}
