# Source: adapted from the s4-main repository (Gu, Goel, Ré, 2022); modified for this thesis.
optimizer = {
    "adam":    "torch.optim.Adam",
    "adamw":   "torch.optim.AdamW",
    "rmsprop": "torch.optim.RMSprop",
    "sgd":     "torch.optim.SGD",
    "lamb":    "src.utils.optim.lamb.JITLamb",
}

scheduler = {
    "constant":        "transformers.get_constant_schedule",
    "plateau":         "torch.optim.lr_scheduler.ReduceLROnPlateau",
    "step":            "torch.optim.lr_scheduler.StepLR",
    "multistep":       "torch.optim.lr_scheduler.MultiStepLR",
    "cosine":          "torch.optim.lr_scheduler.CosineAnnealingLR",
    "constant_warmup": "transformers.get_constant_schedule_with_warmup",
    "linear_warmup":   "transformers.get_linear_schedule_with_warmup",
    "cosine_warmup":   "transformers.get_cosine_schedule_with_warmup",
    "timm_cosine":     "src.utils.optim.schedulers.TimmCosineLRScheduler",
}

callbacks = {
    "timer":                 "src.callbacks.timer.Timer",
    "params":                "src.callbacks.params.ParamsLog",
    "learning_rate_monitor": "pytorch_lightning.callbacks.LearningRateMonitor",
    "model_checkpoint":      "pytorch_lightning.callbacks.ModelCheckpoint",
    "early_stopping":        "pytorch_lightning.callbacks.EarlyStopping",
    "swa":                   "pytorch_lightning.callbacks.StochasticWeightAveraging",
    "rich_model_summary":    "pytorch_lightning.callbacks.RichModelSummary",
    "rich_progress_bar":     "pytorch_lightning.callbacks.RichProgressBar",
    "periodic_checkpoint":   "pytorch_lightning.callbacks.ModelCheckpoint",
    "best_test_checkpoint":  "pytorch_lightning.callbacks.ModelCheckpoint",
    "progressive_resizing":  "src.callbacks.progressive_resizing.ProgressiveResizing",
    "grad_norms":            "src.callbacks.grad_norms.GradNormCallback",
    "activation_routing":    "src.callbacks.activation_routing.ActivationRoutingCallback",
    "grad_norm_probe":       "src.callbacks.grad_norm_probe.GradNormProbeCallback",
    "mtat_per_class":        "src.callbacks.mtat_per_class.MTATPerClassCallback",
    "tokenizer_probe":       "src.callbacks.tokenizer_probe.TokenizerProbeCallback",
    # "profiler": "pytorch_lightning.profilers.PyTorchProfiler",
    "mamba_internals": "src.callbacks.mamba_internals.MambaInternalsCallback",
}

model = {
    # Backbones from this repo
    "model":                 "src.models.sequence.backbones.model.SequenceModel",
    "unet":                  "src.models.sequence.backbones.unet.SequenceUNet",
    # Baseline CNNs
    "ckconv":                "src.models.baselines.ckconv.ClassificationCKCNN",
    "samplecnnse":           "src.models.baselines.samplecnn_se.SampleCNNSE",
}

layer = {
    "id":         "src.models.sequence.base.SequenceIdentity",
    "ffn":        "src.models.sequence.modules.ffn.FFN",
    "conv1d":     "src.models.sequence.convs.conv1d.Conv1d",
    "conv2d":     "src.models.sequence.convs.conv2d.Conv2d",
    "mha":        "src.models.sequence.attention.mha.MultiheadAttention",
    "performer":  "src.models.sequence.attention.linear.Performer",
    "s4":         "src.models.sequence.modules.s4block.S4Block",
    "s4d":        "src.models.sequence.modules.s4block.S4Block",
    "fftconv":    "src.models.sequence.kernels.fftconv.FFTConv",
    "s4nd":       "src.models.sequence.modules.s4nd.S4ND",
    "ckconv":     "src.models.sequence.modules.ckconv_layer.CKConvLayer",
    "flexconv":   "src.models.sequence.modules.ckconv_layer.FlexConvLayer",
    "mamba":      "src.models.sequence.modules.mamba_layer.MambaLayer",
    "bi_mamba":   "src.models.sequence.modules.bi_mamba_layer.BiMambaLayer",
    "dwconv_tokenizer": "src.models.sequence.modules.dwconv_tokenizer.DWConvTokenizer",
    "dwconv_tokenizer_stack": "src.models.sequence.modules.dwconv_tokenizer.DWConvTokenizerStack",
}