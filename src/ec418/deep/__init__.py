"""Phase 7C: phase-pooled and phase-free CNNs on CirCor (docs/PROTOCOL_PHASE7C.md; locked with the protocol).

``frames``    log-mel frames on the 8 ms label grid, encoder input, pooling masks (numpy only)
``model``     encoder, phase-pooled and phase-free heads, batching, training and scoring (PyTorch)
``synthetic`` synthetic positive / negative controls and the benchmark generator (numpy only)
``bind``      ID-and-hash binding of PyTorch scores to patient IDs
"""
