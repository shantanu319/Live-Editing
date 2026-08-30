use unicode_segmentation::UnicodeSegmentation;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Modifiers {
    pub command: bool,
    pub control: bool,
    pub option: bool,
}

impl Modifiers {
    #[must_use]
    pub const fn risks_composition(self) -> bool {
        self.command || self.control || self.option
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClientUpdate {
    Marked(String),
    Commit(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Decision {
    pub handled: bool,
    pub update: Option<ClientUpdate>,
}

impl Decision {
    const fn pass() -> Self {
        Self {
            handled: false,
            update: None,
        }
    }

    fn pass_after(update: ClientUpdate) -> Self {
        Self {
            handled: false,
            update: Some(update),
        }
    }

    fn handled(update: ClientUpdate) -> Self {
        Self {
            handled: true,
            update: Some(update),
        }
    }
}

pub trait WordCorrector {
    fn correction(&self, token: &str, previous_token: Option<&str>) -> Option<String>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Command {
    DeleteBackward,
    WordBoundary,
    ContextBoundary,
    Other,
}

#[derive(Debug, Default)]
pub struct Session {
    token: String,
    previous_token: Option<String>,
}

impl Session {
    #[must_use]
    pub fn token(&self) -> &str {
        &self.token
    }

    #[must_use]
    pub fn previous_token(&self) -> Option<&str> {
        self.previous_token.as_deref()
    }

    pub fn handle_text(
        &mut self,
        text: &str,
        modifiers: Modifiers,
        corrector: &impl WordCorrector,
    ) -> Decision {
        if modifiers.risks_composition() || !is_single_safe_scalar(text) {
            return self.flush_original_clear_context_and_pass();
        }

        let Some(character) = text.chars().next() else {
            return self.flush_original_clear_context_and_pass();
        };
        if is_token_character(character, self.token.is_empty()) {
            self.token.push(character);
            return Decision::handled(ClientUpdate::Marked(self.token.clone()));
        }

        if self.token.is_empty() {
            if is_context_barrier(character) {
                self.previous_token = None;
            }
            return Decision::pass();
        }

        let committed = self.take_corrected(corrector);
        if is_context_barrier(character) {
            self.previous_token = None;
        }
        Decision::handled(ClientUpdate::Commit(format!("{committed}{text}")))
    }

    pub fn handle_command(&mut self, command: Command, corrector: &impl WordCorrector) -> Decision {
        match command {
            Command::DeleteBackward => self.delete_backward(),
            Command::WordBoundary if self.token.is_empty() => Decision::pass(),
            Command::WordBoundary => {
                let committed = self.take_corrected(corrector);
                Decision::pass_after(ClientUpdate::Commit(committed))
            }
            Command::ContextBoundary => self.correct_clear_context_and_pass(corrector),
            Command::Other => self.flush_original_clear_context_and_pass(),
        }
    }

    pub fn take_original_and_reset(&mut self) -> Option<String> {
        self.previous_token = None;
        (!self.token.is_empty()).then(|| std::mem::take(&mut self.token))
    }

    fn delete_backward(&mut self) -> Decision {
        let Some((index, _)) = self.token.grapheme_indices(true).next_back() else {
            self.previous_token = None;
            return Decision::pass();
        };

        self.token.truncate(index);
        Decision::handled(ClientUpdate::Marked(self.token.clone()))
    }

    fn flush_original_clear_context_and_pass(&mut self) -> Decision {
        self.take_original_and_reset()
            .map_or_else(Decision::pass, |text| {
                Decision::pass_after(ClientUpdate::Commit(text))
            })
    }

    fn correct_clear_context_and_pass(&mut self, corrector: &impl WordCorrector) -> Decision {
        let update =
            (!self.token.is_empty()).then(|| ClientUpdate::Commit(self.take_corrected(corrector)));
        self.previous_token = None;
        update.map_or_else(Decision::pass, Decision::pass_after)
    }

    fn take_corrected(&mut self, corrector: &impl WordCorrector) -> String {
        let original = std::mem::take(&mut self.token);
        let corrected = corrector
            .correction(&original, self.previous_token.as_deref())
            .filter(|candidate| !candidate.is_empty())
            .unwrap_or_else(|| original.clone());
        self.previous_token = Some(normalize_context(&corrected));
        corrected
    }
}

fn is_single_safe_scalar(text: &str) -> bool {
    !text.is_empty() && text.chars().count() == 1
}

fn is_token_character(character: char, token_is_empty: bool) -> bool {
    character.is_alphabetic() || (!token_is_empty && matches!(character, '\'' | '\u{2019}' | '-'))
}

fn is_context_barrier(character: char) -> bool {
    matches!(character, '.' | '!' | '?' | ';' | ':' | '\n' | '\r')
}

fn normalize_context(token: &str) -> String {
    token.to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestCorrector;

    impl WordCorrector for TestCorrector {
        fn correction(&self, token: &str, previous_token: Option<&str>) -> Option<String> {
            match (previous_token, token) {
                (_, "teh") => Some("the".into()),
                (Some("happy"), "birhtday") => Some("birthday".into()),
                _ => None,
            }
        }
    }

    fn type_text(session: &mut Session, text: &str) -> Vec<Decision> {
        text.chars()
            .map(|character| {
                session.handle_text(&character.to_string(), Modifiers::default(), &TestCorrector)
            })
            .collect()
    }

    #[test]
    fn marks_a_token_then_commits_correction_and_boundary() {
        let mut session = Session::default();
        let decisions = type_text(&mut session, "teh ");

        assert_eq!(
            decisions.last(),
            Some(&Decision::handled(ClientUpdate::Commit("the ".into())))
        );
        assert_eq!(session.token(), "");
        assert_eq!(session.previous_token(), Some("the"));
    }

    #[test]
    fn supplies_left_context_to_the_corrector() {
        let mut session = Session::default();
        type_text(&mut session, "happy ");
        let decisions = type_text(&mut session, "birhtday.");

        assert_eq!(
            decisions.last(),
            Some(&Decision::handled(ClientUpdate::Commit("birthday.".into())))
        );
    }

    #[test]
    fn passes_a_boundary_when_no_token_is_active() {
        let mut session = Session::default();

        assert_eq!(
            session.handle_text(" ", Modifiers::default(), &TestCorrector),
            Decision::pass()
        );
    }

    #[test]
    fn risky_modifiers_commit_original_text_and_pass_input() {
        let mut session = Session::default();
        type_text(&mut session, "teh");

        let decision = session.handle_text(
            "x",
            Modifiers {
                command: true,
                ..Modifiers::default()
            },
            &TestCorrector,
        );

        assert_eq!(
            decision,
            Decision::pass_after(ClientUpdate::Commit("teh".into()))
        );
        assert_eq!(session.token(), "");
    }

    #[test]
    fn multi_scalar_input_does_not_enter_composition() {
        let mut session = Session::default();

        assert_eq!(
            session.handle_text("word", Modifiers::default(), &TestCorrector),
            Decision::pass()
        );
    }

    #[test]
    fn delete_backward_updates_the_marked_token() {
        let mut session = Session::default();
        type_text(&mut session, "word");

        assert_eq!(
            session.handle_command(Command::DeleteBackward, &TestCorrector),
            Decision::handled(ClientUpdate::Marked("wor".into()))
        );
    }

    #[test]
    fn boundary_command_commits_correction_then_passes_command() {
        let mut session = Session::default();
        type_text(&mut session, "teh");

        assert_eq!(
            session.handle_command(Command::WordBoundary, &TestCorrector),
            Decision::pass_after(ClientUpdate::Commit("the".into()))
        );
    }

    #[test]
    fn unrelated_command_commits_without_correction() {
        let mut session = Session::default();
        type_text(&mut session, "teh");

        assert_eq!(
            session.handle_command(Command::Other, &TestCorrector),
            Decision::pass_after(ClientUpdate::Commit("teh".into()))
        );
        assert_eq!(session.previous_token(), None);
    }

    #[test]
    fn punctuation_clears_context_for_the_next_token() {
        let mut session = Session::default();
        type_text(&mut session, "happy.");

        assert_eq!(session.previous_token(), None);
        let decisions = type_text(&mut session, "birhtday ");
        assert_eq!(
            decisions.last(),
            Some(&Decision::handled(ClientUpdate::Commit("birhtday ".into())))
        );

        type_text(&mut session, "happy ");
        assert_eq!(
            session.handle_text(".", Modifiers::default(), &TestCorrector),
            Decision::pass()
        );
        assert_eq!(session.previous_token(), None);
    }

    #[test]
    fn context_boundary_corrects_then_clears_context() {
        let mut session = Session::default();
        type_text(&mut session, "teh");

        assert_eq!(
            session.handle_command(Command::ContextBoundary, &TestCorrector),
            Decision::pass_after(ClientUpdate::Commit("the".into()))
        );
        assert_eq!(session.previous_token(), None);
    }

    #[test]
    fn shortcut_and_multiscalar_input_clear_prior_context() {
        let mut session = Session::default();
        type_text(&mut session, "happy ");
        session.handle_text(
            "x",
            Modifiers {
                command: true,
                ..Modifiers::default()
            },
            &TestCorrector,
        );
        assert_eq!(session.previous_token(), None);

        type_text(&mut session, "happy ");
        session.handle_text("paste", Modifiers::default(), &TestCorrector);
        assert_eq!(session.previous_token(), None);
    }
}
