Wireless Communication Networks and Systems
Semester Project: Automatic Modulation
Classification Using Deep Learning
Duration: 12 Weeks
Work format: Groups of 4–5 students
Intermediate assessment: Week 10
Final assessment: Week 15
Main tools: Python, NumPy, Matplotlib, scikit-learn, Ten-
sorFlow/Keras or PyTorch
Datasets: RadioML RML2016.10a
Project question
How can deep learning (DL) methods automatically identify the modulation scheme of a
received wireless signal in modern 5G and 6G communication systems, and how does
their classification performance change with the signal-to-noise ratio (SNR) and the
dataset used?
TEACHING TEAM
AD
Dr. Amir Djouama
Associate Professor
Module Coordinator
SY
Dr. Sahraoui Yacine
Assistant Professor
Lab Instructor
HT
Dr. Hakim Tayakout
Assistant Professor
Lab Instructor
NB
Dr. Nadira Benmedakhene
Assistant Professor
Lab Instructor
Academic year: 2026 – 2027
Wireless Communication Networks and Systems AMC Semester Project
Contents
1 Project Overview 2
2 Learning Outcomes 2
3 Dataset 2
3.1 Dataset notes and verification . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3
4 Project Tasks 3
4.1 Task 1: Dataset Download and Exploration . . . . . . . . . . . . . . . . . . . . . . . 3
4.2 Task 2: Signal Visualization and Analysis . . . . . . . . . . . . . . . . . . . . . . . . 3
4.3 Task 3: Data Preparation and VT-CNN2 Baseline . . . . . . . . . . . . . . . . . . . 4
4.4 Intermediate Assessment – Week 10 . . . . . . . . . . . . . . . . . . . . . . . . . . . 6
4.5 Task 4: Advanced Architectures and Comparative Study . . . . . . . . . . . . . . . . 6
4.6 Task 5: Final Evaluation and Comprehensive Report . . . . . . . . . . . . . . . . . . 7
4.7 Final Oral Defense – Week 15 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7
5 Software and Computing Environment 8
6 Scientific and Reproducibility Requirements 8
7 References 8
1
Wireless Communication Networks and Systems AMC Semester Project
1 Project Overview
Modern wireless communication systems, ranging from advanced 5G networks to emerging 6G
paradigms, face unprecedented challenges due to the exponential growth of connected devices,
extreme spectrum congestion, and the coexistence of diverse, dynamic air interfaces. To address
these demands, Intelligent Radio systems leverage machine learning and cognitive capabilities to
dynamically sense, adapt to, and optimize radio frequency (RF) spectrum utilization in real time.
A cornerstone of this intelligence, frequently implemented on Software-Defined Radio (SDR)
platforms, is Automatic Modulation Classification (AMC). AMC is the task of automatically
identifying the modulation format of a received communication signal without requiring prior
knowledge or explicit control signaling from the transmitter. It is critical for cognitive radio, dynamic
spectrum access, spectrum monitoring, interference identification, and adaptive communication
protocols in dense, heterogeneous wireless environments.
In this project, students will develop, train, and evaluate a deep-learning-based AMC sys-
tem embedded within an intelligent radio framework, utilizing the benchmark RadioML dataset:
RML2016.10a. The project follows a gradual learning path: dataset inspection, signal visualization,
preprocessing, baseline classification, deep-learning model design, and performance analysis.
The project is not intended to be a competition based solely on the highest accuracy. Students
must demonstrate a sound experimental methodology, reliable testing, reproducibility, and the ability
to interpret their results from both signal-processing and machine-learning perspectives.
2 Learning Outcomes
By the end of the project, students should be able to:
•Explain the role of Intelligent Radio and AMC in modern wireless communication systems
(5G/6G).
•Interpret complex baseband signals using their in-phase (I) and quadrature (Q) components.
•Explain how additive noise and SNR affect received signal observations.
•Load, inspect, and manipulate RadioML datasets using Python.
•Visualize signals in the time domain, frequency domain, and I/Q plane.
•Prepare labelled datasets for supervised machine learning without data leakage.
•Implement a VT-CNN2 baseline classifier and explore more advanced deep learning architectures
(such as CNN-LSTM, CLDNN, ResNet-1D, or Transformers) for enhanced signal classification.
•Evaluate classifiers using accuracy, precision, recall, F1-score, confusion matrices, and latent-space
feature visualization via t-SNE.
•Analyze classification performance as a function of SNR.
•Discuss experimental limitations and domain shifts in RF machine learning.
•Present technical findings in a scientific report and oral presentation.
3 Dataset
RML2016.10a is a widely used RadioML benchmark for modulation recognition. The commonly
distributed version contains 11 modulation classes, complex I/Q observations with 128 time samples
per example (N = 128), and SNR values from −20 dB to +18 dB in 2 dB increments. The dataset
is distributed as a Python Pickle file and serves as a fast-iteration benchmark for the VT-CNN2
baseline.
2
Wireless Communication Networks and Systems AMC Semester Project
3.1 Dataset notes and verification
Dataset versions and distributions may differ. Before starting the experiments, each group must
verify the actual downloaded files and report:
•the file name, format, and exact file size;
•the available modulation labels and SNR values;
•the number of examples per modulation and SNR, where applicable;
•the shape and data type of the signal arrays.
Suggested source. DeepSig dataset page: https://www.deepsig.ai/datasets. Students should
use the official dataset description and any accompanying documentation. They must cite the dataset
source in their reports.
4 Project Tasks
4.1 Task 1: Dataset Download and Exploration
Objectives: Obtain the dataset and understand its organization.
Required work:
1. Download RML2016.10a from a documented source.
2. Set up a Python environment and install the required packages.
3. Load the Pickle files using suitable Python libraries.
4. Identify all modulation classes and SNR values.
5. Determine the number of observations and the shape of each observation.
6. Examine class balance and the distribution of examples across SNR values.
7. Prepare a dataset description and summary table.
Questions:
•What information is represented by the I and Q components?
•Why are complex baseband samples useful for modulation recognition?
•What does the SNR represent?
•Why does the dataset contain observations at different SNR values?
Deliverables: a working data-loading script, a dataset description table, and a short exploratory
analysis.
4.2 Task 2: Signal Visualization and Analysis
Objectives: Connect wireless communication concepts to the signal representations used by the
classifiers.
Each group must select at least six representative modulation classes available in the dataset
(e.g., covering PSK, QAM, and AM/FSK families). Use the following SNR values for visualization:
SNR ∈{−10, 0, +10 + 18} dB.
3
Wireless Communication Networks and Systems AMC Semester Project
A. Time-domain visualization
•Plot the I component against time.
•Plot the Q component against time.
•Plot I and Q together in the same subplots to compare relative amplitudes and phase relationships.
•Compare the same modulation at the three selected SNR values.
B. I/Q constellation visualization
•Plot Q against I for each selected modulation.
•Show how the constellation changes with SNR.
•Explain the effects of noise and distinguishable signal structures.
C. Frequency-domain visualization
•Compute and plot the magnitude spectrum using the FFT.
•State the FFT length and any windowing or normalization used.
•Compare selected modulation examples and discuss the limitations of identifying modulation
from a spectrum alone.
Questions:
•Why does a constellation become more dispersed at low SNR?
•Which modulation types appear easiest or hardest to distinguish visually?
•Can two modulation types have similar-looking constellations at low SNR?
•What information can be observed in the time and frequency domains?
Deliverables: labelled time-domain plots, constellation diagrams, FFT plots, and a written
interpretation.
4.3 Task 3: Data Preparation and VT-CNN2 Baseline
Objectives: Prepare a reliable supervised-learning pipeline using the RML2016.10a dataset and
establish a robust baseline performance using the reference VT-CNN2 architecture [1].
A. Input representation. For an observation from RML2016.10a containing N = 128 complex
samples, represent the input as two real-valued channels:
X=
[︄
I[0] I[1] ··· I[127]
Q[0] Q[1] ··· Q[127]
]︄
∈R2×128.
The target is the modulation-class label (11 classes).
B. Label encoding. Convert modulation names into integer class labels (0 to 10). Store the
mapping and use the same mapping consistently during training, testing, and confusion-matrix
generation.
4
Wireless Communication Networks and Systems AMC Semester Project
C. Dataset splitting. Using RML2016.10a, apply the following initial data split:
•Training set: 70%;
•Validation set: 15%;
•Test set: 15%.
The split must preserve the distribution of modulation classes across all SNR values (stratified split).
The test set must remain untouched until final evaluation to avoid any data leakage.
D. Preprocessing. Investigate and document for RML2016.10a:
•I/Q normalization strategies (e.g., L2 energy normalization per frame) computed strictly from
the training subset;
•label encoding consistency;
•reproducibility settings, including fixed random seeds.
E. Reference VT-CNN2 Architecture. Implement the reference VT-CNN2 model as detailed
in Table 1 [1]. Note that VT-CNN2 uses sequential 2D convolutions without pooling layers to
preserve fine-grained temporal phase information.
Table 1: Reference CNN2 architecture (VT-CNN2) for RML2016.10a [1].
Layer Type Filter / Unit Details Output Shape Activation
Input Normalized I/Q frame (2, 128, 1) –
ZeroPadding2D Padding (0, 2) (2, 132, 1) –
Conv2D 256 filters, kernel (1 ×3), valid (2, 130, 256) ReLU
Dropout Rate: 0.6 (2, 130, 256) –
ZeroPadding2D Padding (0, 2) (2, 134, 256) –
Conv2D 80 filters, kernel (2 ×3), valid (1, 132, 80) ReLU
Dropout Rate: 0.6 (1, 132, 80) –
Flatten – (10560) –
Dense (FC) 256 units (256) ReLU
Dropout Rate: 0.6 (256) –
Dense (Output) 11 units (11) Softmax
Initializers: Glorot uniform (Conv2D), He normal (Dense 256). Training: Adam (learning rate 10−3), sparse
categorical cross-entropy, batch size 1024, best validation-loss weights kept (early stopping, patience 10).
The zero-padding and initializers follow the public reference code and are not stated in [1].
F. Evaluation and Deliverables. Evaluate the trained VT-CNN2 baseline model on the test
split of RML2016.10a.
Deliverables:
•Fully documented preprocessing and data splitting code for RML2016.10a;
•The trained VT-CNN2 baseline model weights and architecture summary;
•Performance evaluation plots on RML2016.10a, including:
1. Overall classification accuracy versus SNR curves;
2. Confusion matrices at selected SNR values (e.g., −10 dB, 0 dB, +10 dB, +18 dB);
3. Computational cost assessment (e.g., training time, inference time, or parameter count).
•A short intermediate report section interpreting the baseline results and limitations.
5
Wireless Communication Networks and Systems AMC Semester Project
4.4 Intermediate Assessment – Week 10
The intermediate assessment checks whether the group has built a rigorous experimental foundation
and successfully established the baseline pipeline on the RML2016.10a dataset prior to moving
toward advanced architectures.
Expected deliverables and presentation contents:
•Confirmation of dataset download and environment setup;
•Data structure and specifications of the RML2016.10a dataset;
•Time-domain, constellation, and frequency-domain (FFT) signal visualizations;
•Fully functional preprocessing pipeline, normalization, and leakage-free train/validation/test split;
•Trained VT-CNN2 baseline model on RML2016.10a with preliminary evaluation results;
•Critical analysis of baseline limitations and signal behavior at low vs. high SNR.
Assessment format: 6–8 page intermediate progress report, a 5-minute oral presentation,
followed by technical Q&A.
Evaluation Criterion
Dataset setup and structure analysis
Signal visualization (Time, Constellation, Spectrum) and physical
interpretation
Data preprocessing, normalization, and split integrity
VT-CNN2 baseline implementation, training, and preliminary eval-
uation results
Critical discussion of initial results and computational cost
Report quality, code documentation, and oral presentation
Total 20
4.5 Task 4: Advanced Architectures and Comparative Study
Objectives: Explore and implement advanced deep learning architectures using the RML2016.10a
dataset, and compare their performance against the VT-CNN2 baseline established in Task 3.
A. Advanced Modeling Options. Implement and train at least one or two advanced architectures,
choosing from:
1. Sequential / Hybrid Architectures:
•CNN-LSTM / CLDNN: combining convolutional feature extraction with recurrent
layers.
•ResNet or Transformer-based models: utilizing deep residual shortcuts or self-
attention mechanisms.
2. 2D Image-Based Representations (Vision Approach): Transform raw I/Q samples into
two-dimensional representations to train standard 2D-CNN architectures:
•Constellation Diagrams / Phase Space Plots: mapping I/Q points into 2D density
histograms.
•Time-Frequency Spectrograms: computing Short-Time Fourier Transforms (STFT)
or Choi-Williams distributions.
6
Wireless Communication Networks and Systems AMC Semester Project
B. Hyperparameter Tuning and Regularization. Tune key hyperparameters (e.g., learning
rates, network depth, hidden units, attention heads, or dropout rates) to optimize accuracy. Use
validation splits to monitor overfitting and apply early stopping.
C. Comparative Evaluation and t-SNE Analysis. Evaluate all models across the full SNR
range of RML2016.10a and conduct feature-space analysis:
•Compare overall classification accuracy versus SNR curves against the VT-CNN2 baseline.
•Generate confusion matrices at critical SNR thresholds (e.g., −10 dB, 0 dB, +10 dB, +18 dB).
•Apply t-SNE on latent feature embeddings of the penultimate layer to visualize class separability.
Deliverables:
•Implementation source code and trained weights for the advanced models;
•Comparative evaluation report including accuracy/SNR curves, confusion matrices, and t-SNE
scatter plots;
•Computational complexity analysis and trade-off discussion.
4.6 Task 5: Final Evaluation and Comprehensive Report
Objectives: Consolidate all experimental findings, synthesize the comparative study between the
baseline and advanced models, and deliver the final project report and defense.
A. Final Synthesis and Discussion. Synthesize the complete journey into a cohesive analysis,
discussing noise impact, latent space separation, computational trade-offs, and reproducibility lessons.
B. Required Performance Metrics. Macro-F1, Precision, Recall, Accuracy vs. SNR curves,
confusion matrices, training/validation loss curves, and model complexity metrics.
C. Final Deliverables.
1. Complete Source Code Repository: fully documented Python scripts or notebooks structured
cleanly with fixed random seeds.
2. Final Technical Report (12–18 pages): written following professional IEEE conference
formatting standards.
3. Final Presentation Slides: summarizing methodology, comparative results, and conclusions.
4.7 Final Oral Defense – Week 15
Each group will present their work during a final session (5–10 minute presentation followed by live
demonstration and Q&A).
Final Evaluation Criterion
Overall pipeline completeness and code reproducibility
Quality of advanced model proposed implementation
Thoroughness of comparative evaluation (Accuracy/SNR, confusion
matrices)
Computational complexity and technical discussion
Technical depth and rigor of the final report
Oral presentation, live demonstration, and defense Q&A
Total 20
7
Wireless Communication Networks and Systems AMC Semester Project
5 Software and Computing Environment
Recommended tools:
•Python 3.10 or 3.11;
•NumPy and SciPy for numerical processing;
•Matplotlib and Seaborn for visualization;
•scikit-learn for metrics, data splitting, and evaluation tools;
•h5py or Pickle handlers for dataset access;
•TensorFlow/Keras or PyTorch for deep learning;
•Jupyter Notebook, Google Colab, Kaggle, or Spyder.
6 Scientific and Reproducibility Requirements
All groups must follow these rules:
1. Prevent data leakage. Do not use test data for training, model selection, hyperparameter
tuning, or normalization estimation.
2. Document the split. State how data were divided (70/15/15) and ensure stratification.
3. Report more than accuracy. Include macro-F1, precision, recall, and confusion matrices.
4. Make results reproducible. Provide code, configuration files, random seeds, and clear execution
instructions.
5. Interpret results honestly. Ground all discussions in physical signal-processing principles and
empirical observations.
7 References
[1] J. O’Shea et al., “Convolutional Radio Modulation Recognition Networks,” Engineering Applica-
tions of Neural Networks (EANN), Springer, CCIS, vol. 629, pp. 213–226, 2016.
[2] T. J. O’Shea et al., “Over-the-Air Deep Learning Based Radio Signal Classification,” IEEE
Journal of Selected Topics in Signal Processing, vol. 12, no. 1, pp. 168–179, Feb. 2018.
[3] S. Wu et al., “A transformer-based framework with complex-valued convolution and enhanced
Bi-LSTM for automatic modulation recognition,” Physical Communication, vol. 73, art. 102824,
2025.
[4] S. Islam et al., “Designing novel deep learning based frameworks for performance improvement of
automatic modulation classification,” Engineering Applications of Artificial Intelligence, vol. 152,
art. 110796, 2025.
[5] M. H. Rahman et al., “Joint deep learning–empowered efficient automatic modulation recognition
for fifth-generation-and-beyond wireless systems,” Engineering Applications of Artificial Intelligence,
vol. 177, part 1, art. 114851, 2026.
[6] H. Zeng, W. Quan, Z. Chen, Z. Wu, and R. Peng, “TCA-Net: A Multi-Frequency Interactive
Learning Network for Automatic Modulation Recognition,” Signal Processing, vol. 226, p. 109670,
2025.