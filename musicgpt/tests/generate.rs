#[cfg(test)]
mod tests {
    use insta::assert_snapshot;
    use tempfile::TempDir;

    use crate::common::{run_cli, snapshot_settings};

    #[test]
    fn rejects_missing_prompt() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        let err = run_cli(tmp.path(), &[]).unwrap_err();
        assert_snapshot!(
            err,
            @"a <PROMPT> or subcommand is required (try `musicgpt --help`, `musicgpt ask`, `musicgpt extract`, `musicgpt daemon`, or `musicgpt models`)"
        );
    }

    #[test]
    fn rejects_non_generation_models() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        let ask_err = run_cli(
            tmp.path(),
            &["jazz", "--model", "audio-flamingo-next", "--backend", "cpu"],
        )
        .unwrap_err();
        assert_snapshot!(
            ask_err,
            @"'audio-flamingo-next' is an audio Q&A model; use `musicgpt ask <audio> <question> --model audio-flamingo-next`"
        );

        let extract_err = run_cli(
            tmp.path(),
            &["drums", "--model", "sam-audio-small", "--backend", "cpu"],
        )
        .unwrap_err();
        assert_snapshot!(
            extract_err,
            @"'sam-audio-small' is an audio extraction model; use `musicgpt extract <audio> <prompt> --model sam-audio-small`"
        );
    }
}
