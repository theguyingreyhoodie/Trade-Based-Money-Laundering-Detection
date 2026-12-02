"""Real-label check on Korea Customs Service import declarations (Jeong et al., 2022).

The declarations are a CTGAN-synthesised release of 24.7 million real import declarations
(January 2020 to June 2021) of the Korea Customs Service; the fraud labels come from real
inspections. They hold customs data only (no payments, no bills of lading), so this track
tests the customs side of the system: price, weight, origin and routing indicators plus each
office's own inspection history, federated across customs offices.
"""
