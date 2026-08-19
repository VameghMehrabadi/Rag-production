class PromptEngineError(Exception):
    """Base class for all prompt-engine failures."""


class SpecViolationError(PromptEngineError):
    """A component or manifest violates the APS-MASTER component contract."""


class MissingDependencyError(PromptEngineError):
    """An active component depends on a component that is not available."""


class CompositionConflictError(PromptEngineError):
    """Two active components declare a conflict (APS-MASTER 4.2 rule 4)."""


class RequiredLibraryError(PromptEngineError):
    """An always-required library (e.g. LIB-001) is missing from composition."""
