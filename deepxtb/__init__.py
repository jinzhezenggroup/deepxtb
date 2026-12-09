"""DeepXTB-SC-DPA4 public Python API.

Public objects validate charge/multiplicity semantics and expose the
differentiable correction model. The research-only native callback bridge is
available explicitly as :class:`NativeSCCBridge` and never changes the
released xTBloom package.
"""

from .backend import (
    BackendResult,
    SCCBridge,
    SCCValidationError,
    StructureInput,
    XTBloomBackend,
)
from .bundle import (
    RadialInferenceBundle,
    RadialInferenceConfig,
    load_radial_inference_bundle,
    save_radial_inference_bundle,
)
from .calculator import DeepXTBCalculator, DeepXTBResult
from .dataset import (
    AtomicEnergyOffsetFit,
    FeatureSet,
    build_and_write_dataset,
    build_training_frame,
    build_training_frames,
    fit_atomic_energy_offsets,
    write_training_frames,
)
from .descriptor import PDMDescriptor, PDMDescriptorConfig, make_charge_spin_descriptor
from .force import compute_frozen_correction_force
from .frozen_baseline import FrozenBaselineSnapshot
from .geometry import radial_feature_dim, radial_geometry_features
from .implicit import ImplicitAdjointResult, implicit_adjoint_gradients
from .initial_state import GFN2SCCIOResult, GFN2SCCState
from .initial_state_bundle import (
    InitialStateBundle,
    load_initial_state_bundle,
    save_initial_state_bundle,
)
from .initial_state_model import (
    GeometricInitialStateModel,
    LocalEquivariantInitialStateModel,
    LocalEquivariantV2InitialStateModel,
    PredictedState,
    SupervisedStateDataset,
    SupervisedStateFrame,
    load_supervised_states,
    make_initial_state_model,
)
from .initial_state_native import (
    DEEPXTB_INITIAL_STATE_KERNEL_ENV,
    INITIAL_STATE_KERNEL_ABI_VERSION,
    CompiledLocalEquivariantPredictor,
    build_initial_state_kernel,
    kernel_source_path,
    kernel_source_sha256,
    load_initial_state_kernel,
)
from .model import CorrectionResult, DeepXTBDPA4Model
from .native_bridge import (
    DifferentiableSCCBatchResult,
    DifferentiableSCCResult,
    NativeSCCBridge,
)
from .native_config import (
    NATIVE_ABI_VERSION,
    NativeABICheck,
    NativeLibraryError,
    NativeLibraryReport,
    NativeLibrarySelection,
    inspect_native_library,
    load_native_library,
    native_library_environment,
    resolve_native_library,
    select_native_library,
)
from .reference_data import (
    BOHR_PER_ANGSTROM,
    HARTREE_PER_EV,
    ReferenceDataset,
    ReferenceFrame,
    load_reference_dataset,
    load_reference_frames,
    save_reference_dataset,
)
from .state import ChargeSpinCondition, validate_electronic_state
from .toy import ToyBackend
from .training import (
    TrainingBatch,
    TrainingFrame,
    collate_training_frames,
    correction_loss,
    load_training_frame,
    load_training_frames,
    predict_energy_force,
    save_training_frame,
    scc_train_batch_step,
    scc_train_step,
    scc_train_step_implicit,
    train_step,
)

__all__ = [
    "BackendResult",
    "RadialInferenceBundle",
    "RadialInferenceConfig",
    "BOHR_PER_ANGSTROM",
    "AtomicEnergyOffsetFit",
    "ChargeSpinCondition",
    "CompiledLocalEquivariantPredictor",
    "CorrectionResult",
    "DEEPXTB_INITIAL_STATE_KERNEL_ENV",
    "DifferentiableSCCBatchResult",
    "DifferentiableSCCResult",
    "DeepXTBCalculator",
    "DeepXTBDPA4Model",
    "DeepXTBResult",
    "FeatureSet",
    "FrozenBaselineSnapshot",
    "HARTREE_PER_EV",
    "INITIAL_STATE_KERNEL_ABI_VERSION",
    "ImplicitAdjointResult",
    "InitialStateBundle",
    "GFN2SCCIOResult",
    "GFN2SCCState",
    "GeometricInitialStateModel",
    "LocalEquivariantInitialStateModel",
    "LocalEquivariantV2InitialStateModel",
    "NATIVE_ABI_VERSION",
    "NativeABICheck",
    "NativeLibraryError",
    "NativeLibraryReport",
    "NativeLibrarySelection",
    "PDMDescriptor",
    "PredictedState",
    "SCCValidationError",
    "PDMDescriptorConfig",
    "NativeSCCBridge",
    "ReferenceDataset",
    "ReferenceFrame",
    "SCCBridge",
    "StructureInput",
    "SupervisedStateFrame",
    "SupervisedStateDataset",
    "ToyBackend",
    "TrainingBatch",
    "TrainingFrame",
    "XTBloomBackend",
    "build_and_write_dataset",
    "build_initial_state_kernel",
    "build_training_frame",
    "build_training_frames",
    "collate_training_frames",
    "compute_frozen_correction_force",
    "correction_loss",
    "fit_atomic_energy_offsets",
    "load_radial_inference_bundle",
    "load_initial_state_bundle",
    "load_supervised_states",
    "load_training_frame",
    "load_training_frames",
    "load_reference_dataset",
    "load_reference_frames",
    "make_charge_spin_descriptor",
    "make_initial_state_model",
    "native_library_environment",
    "inspect_native_library",
    "kernel_source_path",
    "kernel_source_sha256",
    "load_initial_state_kernel",
    "load_native_library",
    "implicit_adjoint_gradients",
    "predict_energy_force",
    "radial_feature_dim",
    "radial_geometry_features",
    "resolve_native_library",
    "select_native_library",
    "save_radial_inference_bundle",
    "save_initial_state_bundle",
    "save_training_frame",
    "save_reference_dataset",
    "scc_train_batch_step",
    "scc_train_step",
    "scc_train_step_implicit",
    "train_step",
    "validate_electronic_state",
    "write_training_frames",
]

__version__ = "0.1.0.dev0"
