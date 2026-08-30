use std::cell::RefCell;
use std::sync::OnceLock;

use corrector_core::{BuildError, Corrector};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyObject, Sel};
use objc2::{AnyThread, ClassType, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2::{define_class, msg_send, sel};
use objc2_app_kit::NSApplication;
use objc2_foundation::{NSObjectProtocol, NSRange, NSString};
use objc2_input_method_kit::{IMKInputController, IMKServer};

use crate::session::{ClientUpdate, Command, Decision, Modifiers, Session, WordCorrector};

const CONNECTION_NAME: &str = "com.shantanu319.LiveEditing.InputMethod_Connection";
const BUNDLE_IDENTIFIER: &str = "com.shantanu319.LiveEditing.InputMethod";
const UNIGRAMS: &str = include_str!("../../../data/frequency_dictionary_en_82_765.txt");
const BIGRAMS: &str = include_str!("../../../data/frequency_bigramdictionary_en_243_342.txt");

static CORRECTOR: OnceLock<Corrector> = OnceLock::new();

#[derive(Debug)]
pub enum RunError {
    NotMainThread,
    InvalidModel(BuildError),
    ServerInitialization,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotMainThread => {
                formatter.write_str("input method must start on the main thread")
            }
            Self::InvalidModel(error) => {
                write!(formatter, "invalid embedded language model: {error}")
            }
            Self::ServerInitialization => {
                formatter.write_str("InputMethodKit server failed to initialize")
            }
        }
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidModel(error) => Some(error),
            Self::NotMainThread | Self::ServerInitialization => None,
        }
    }
}

impl From<BuildError> for RunError {
    fn from(error: BuildError) -> Self {
        Self::InvalidModel(error)
    }
}

#[derive(Default)]
struct ControllerIvars {
    session: RefCell<Session>,
}

define_class!(
    #[unsafe(super(IMKInputController))]
    #[thread_kind = MainThreadOnly]
    #[name = "LiveEditingInputController"]
    #[ivars = ControllerIvars]
    struct LiveEditingInputController;

    impl LiveEditingInputController {
        #[unsafe(method_id(initWithServer:delegate:client:))]
        fn init_with_server(
            this: Allocated<Self>,
            server: Option<&IMKServer>,
            delegate: Option<&AnyObject>,
            input_client: Option<&AnyObject>,
        ) -> Option<Retained<Self>> {
            let this = this.set_ivars(ControllerIvars::default());
            unsafe {
                msg_send![super(this), initWithServer: server, delegate: delegate, client: input_client]
            }
        }

        #[unsafe(method(inputText:client:))]
        fn input_text(&self, text: Option<&NSString>, client: Option<&AnyObject>) -> bool {
            self.handle_input(text, client)
        }

        #[unsafe(method(didCommandBySelector:client:))]
        fn did_command(&self, selector: Option<Sel>, client: Option<&AnyObject>) -> bool {
            corrector().is_some_and(|corrector| {
                let command = selector.map_or(Command::Other, command_for_selector);
                let decision = self
                    .ivars()
                    .session
                    .borrow_mut()
                    .handle_command(command, corrector);
                apply_decision(client, decision)
            })
        }

        #[unsafe(method(commitComposition:))]
        fn commit_composition(&self, client: Option<&AnyObject>) {
            if let Some(corrector) = corrector() {
                let decision = self
                    .ivars()
                    .session
                    .borrow_mut()
                    .handle_command(Command::ContextBoundary, corrector);
                apply_decision(client, decision);
            }
        }

        #[unsafe(method(deactivateServer:))]
        fn deactivate_server(&self, client: Option<&AnyObject>) {
            let original = self.ivars().session.borrow_mut().take_original_and_reset();
            if let (Some(client), Some(original)) = (client, original) {
                insert_text(client, &original);
            }
        }
    }

    unsafe impl NSObjectProtocol for LiveEditingInputController {}
);

impl LiveEditingInputController {
    fn handle_input(&self, text: Option<&NSString>, client: Option<&AnyObject>) -> bool {
        if client.is_none() {
            return false;
        }
        let Some(corrector) = corrector() else {
            return false;
        };

        let decision = if let Some(text) = text {
            self.ivars().session.borrow_mut().handle_text(
                &text.to_string(),
                Modifiers::default(),
                corrector,
            )
        } else {
            self.ivars()
                .session
                .borrow_mut()
                .handle_command(Command::Other, corrector)
        };

        apply_decision(client, decision)
    }
}

impl WordCorrector for Corrector {
    fn correction(&self, token: &str, previous_token: Option<&str>) -> Option<String> {
        self.correct_token(token, previous_token)
            .map(|correction| correction.replacement)
    }
}

#[must_use]
fn corrector() -> Option<&'static Corrector> {
    CORRECTOR.get()
}

fn initialize_corrector() -> Result<&'static Corrector, BuildError> {
    if let Some(corrector) = CORRECTOR.get() {
        return Ok(corrector);
    }
    let corrector = Corrector::from_frequency_text(UNIGRAMS, Some(BIGRAMS))?;
    Ok(CORRECTOR.get_or_init(|| corrector))
}

fn command_for_selector(selector: Sel) -> Command {
    if selector == sel!(deleteBackward:) {
        Command::DeleteBackward
    } else if matches!(
        selector,
        value if value == sel!(insertNewline:)
            || value == sel!(insertLineBreak:)
            || value == sel!(insertParagraphSeparator:)
            || value == sel!(insertTab:)
            || value == sel!(insertBacktab:)
    ) {
        Command::ContextBoundary
    } else {
        Command::Other
    }
}

fn apply_decision(client: Option<&AnyObject>, decision: Decision) -> bool {
    let Some(client) = client else {
        return false;
    };

    if let Some(update) = decision.update {
        match update {
            ClientUpdate::Marked(text) => set_marked_text(client, &text),
            ClientUpdate::Commit(text) => insert_text(client, &text),
        }
    }
    decision.handled
}

fn set_marked_text(client: &AnyObject, text: &str) {
    let text = NSString::from_str(text);
    let selection = NSRange::new(text.length(), 0);
    let not_found = isize::MAX.unsigned_abs();
    let replacement = NSRange::new(not_found, not_found);
    unsafe {
        let _: () = msg_send![client, setMarkedText: &*text, selectionRange: selection, replacementRange: replacement];
    }
}

fn insert_text(client: &AnyObject, text: &str) {
    let text = NSString::from_str(text);
    let not_found = isize::MAX.unsigned_abs();
    let replacement = NSRange::new(not_found, not_found);
    unsafe {
        let _: () = msg_send![client, insertText: &*text, replacementRange: replacement];
    }
}

#[allow(clippy::missing_errors_doc)]
pub fn run() -> Result<(), RunError> {
    let marker = MainThreadMarker::new().ok_or(RunError::NotMainThread)?;
    initialize_corrector()?;
    let _ = LiveEditingInputController::class();
    let connection_name = NSString::from_str(CONNECTION_NAME);
    let bundle_identifier = NSString::from_str(BUNDLE_IDENTIFIER);
    let Some(_server) = (unsafe {
        IMKServer::initWithName_bundleIdentifier(
            IMKServer::alloc(),
            Some(&connection_name),
            Some(&bundle_identifier),
        )
    }) else {
        return Err(RunError::ServerInitialization);
    };
    NSApplication::sharedApplication(marker).run();
    Ok(())
}
