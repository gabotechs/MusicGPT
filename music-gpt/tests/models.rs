#[cfg(test)]
mod tests {
    use insta::assert_snapshot;
    use tempfile::TempDir;

    use crate::common::{run_cli, snapshot_settings};

    #[test]
    fn lists_models_and_persists_default_per_workflow() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        let listed = run_cli(tmp.path(), &["models"]).unwrap();
        assert_snapshot!(listed, @"
        outcome:
          models.listed
            default_generate: stable-audio-3-small
            default_ask: audio-flamingo-next
            default_extract: sam-audio-small
            models:
              - stable-audio-3-small
              - stable-audio-3-medium
              - magenta-rt2-small
              - magenta-rt2-base
              - ace-music-v1-flash
              - ace-step-1.5-turbo
              - audio-flamingo-next
              - music-flamingo-2601
              - sam-audio-small
              - sam-audio-base
              - sam-audio-large
        stages:
          - models.list (<DURATION>)
        total: <DURATION>
        ");

        let set_gen = run_cli(tmp.path(), &["models", "default", "magenta-rt2-base"]).unwrap();
        assert_snapshot!(set_gen, @"
        outcome:
          models.default
            model: magenta-rt2-base
            saved: true
        stages:
          - models.default (<DURATION>) [magenta-rt2-base]
        total: <DURATION>
        ");

        let set_ask = run_cli(tmp.path(), &["models", "default", "music-flamingo-2601"]).unwrap();
        assert_snapshot!(set_ask, @"
        outcome:
          models.default
            model: music-flamingo-2601
            saved: true
        stages:
          - models.default (<DURATION>) [music-flamingo-2601]
        total: <DURATION>
        ");

        let set_extract = run_cli(tmp.path(), &["models", "default", "sam-audio-large"]).unwrap();
        assert_snapshot!(set_extract, @"
        outcome:
          models.default
            model: sam-audio-large
            saved: true
        stages:
          - models.default (<DURATION>) [sam-audio-large]
        total: <DURATION>
        ");

        let listed_after = run_cli(tmp.path(), &["models"]).unwrap();
        assert_snapshot!(listed_after, @"
        outcome:
          models.listed
            default_generate: magenta-rt2-base
            default_ask: music-flamingo-2601
            default_extract: sam-audio-large
            models:
              - stable-audio-3-small
              - stable-audio-3-medium
              - magenta-rt2-small
              - magenta-rt2-base
              - ace-music-v1-flash
              - ace-step-1.5-turbo
              - audio-flamingo-next
              - music-flamingo-2601
              - sam-audio-small
              - sam-audio-base
              - sam-audio-large
        stages:
          - models.list (<DURATION>)
        total: <DURATION>
        ");
    }
}
