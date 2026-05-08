CE5001 research project HuangLixuan  

UA V-based concrete crack detection is essential for structural health monitoring. Standard
deep learning detectors struggle in complex engineering environments. They fail against
out-of-distribution (OOD) backgrounds, surface contaminants, and motion blur. This study
proposes a deployment-oriented Confidence-Aware System. The framework abandons the
conventional end-to-end detection paradigm. It integrates semantic screening,
contamination-aware routing, and clarity-based confidence compensation. A truncated
ResNet-50 network extracts global semantic features. Mahalanobis distance metrics
quantify domain shifts. This mechanism decisively rejects irrelevant OOD inputs. It
simultaneously isolates contaminated surfaces for targeted review. Furthermore, Laplacian
variance evaluates image sharpness. A dynamic compensation mechanism corrects
YOLOv8 confidence scores for blurred targets. Experimental results confirm the system's
exceptional effectiveness. Multi-stage routing accuracy reaches 97%. The integrated
workflow achieves an F1-score of 0.97. It maintains perfect OOD specificity (1.00). It
significantly improves blur recall to 0.93. The proposed system enhances detection
robustness, minimizes false alarms, and optimizes computational efficiency. It provides a
highly reliable solution for real-world automated infrastructure inspection./readme