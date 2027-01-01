use std::path::PathBuf;

use clap::Parser;
use music_gpt::cli::{Args, AudioInput, Backend, OutputTarget};
use music_gpt::model_manager::ModelId;

#[test]
fn parses_minimal_prompt_with_defaults() {
    let args = Args::try_parse_from(["musicgpt", "lofi hip hop"]).unwrap();

    assert_eq!(args.prompt, "lofi hip hop");
    assert_eq!(args.model, ModelId::StableAudio3Small);
    assert_eq!(args.secs, 10.0);
    assert_eq!(args.strength, 0.5);
    assert_eq!(args.seed, None);
    assert_eq!(args.backend, Backend::Best);
    assert!(!args.verbose);
    assert_eq!(args.audio_input(), None);
}

#[test]
fn parses_all_model_slugs_and_flags() {
    for &id in ModelId::ALL {
        let slug = id.to_string();
        let args = Args::try_parse_from([
            "musicgpt",
            "liquid dnb",
            "--model",
            &slug,
            "--secs",
            "45.5",
            "--output",
            "out.wav",
            "--audio",
            "in.wav",
            "--strength",
            "0.75",
            "--seed",
            "42",
            "--backend",
            "metal",
            "--verbose",
        ])
        .unwrap();

        assert_eq!(args.model, id);
        assert_eq!(args.secs, 45.5);
        assert_eq!(args.audio_input(), Some(AudioInput::File(PathBuf::from("in.wav"))));
        assert_eq!(args.strength, 0.75);
        assert_eq!(args.seed, Some(42));
        assert_eq!(args.backend, Backend::Metal);
        assert!(args.verbose);
    }
}

#[test]
fn resolves_output_target_for_tty_pipe_and_dash() {
    let omitted = Args::try_parse_from(["musicgpt", "beat"]).unwrap();
    assert_eq!(
        omitted.resolve_output_target(true),
        OutputTarget::File(PathBuf::from("musicgpt-generated.wav"))
    );
    assert_eq!(omitted.resolve_output_target(false), OutputTarget::Stdout);

    let dash = Args::try_parse_from(["musicgpt", "beat", "-o", "-"]).unwrap();
    assert_eq!(dash.resolve_output_target(true), OutputTarget::Stdout);
    assert_eq!(dash.resolve_output_target(false), OutputTarget::Stdout);

    let file = Args::try_parse_from(["musicgpt", "beat", "-o", "song.wav"]).unwrap();
    assert_eq!(
        file.resolve_output_target(false),
        OutputTarget::File(PathBuf::from("song.wav"))
    );
}

#[test]
fn resolves_audio_dash_as_stdin() {
    let args = Args::try_parse_from(["musicgpt", "jazz remix", "--audio", "-"]).unwrap();

    assert_eq!(args.audio_input(), Some(AudioInput::Stdin));
}

#[test]
fn rejects_missing_prompt_and_invalid_numeric_flags() {
    assert!(Args::try_parse_from(["musicgpt"]).is_err());
    assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "0"]).is_err());
    assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "-5"]).is_err());
    assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "nan"]).is_err());
    assert!(Args::try_parse_from(["musicgpt", "beat", "--strength", "-0.1"]).is_err());
    assert!(Args::try_parse_from(["musicgpt", "beat", "--strength", "1.1"]).is_err());
}
