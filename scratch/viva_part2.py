# viva_part2.py: Questions 91 to 167 (Sections 6 to 10)

SECTIONS_PART2 = [
    {
        "section_id": 6,
        "section_title": "6. Deep Learning and Model Questions",
        "qa": [
            (
                "Which machine-learning or deep-learning model did you use?",
                "We implemented a comparative suite including EEGNet-Baseline, EEG-TCNet, and our proposed PyraConvTNet (Feature Pyramid Temporal Convolutional Network with Fuzzy Softmax Calibration)."
            ),
            (
                "Why did you choose this model?",
                "PyraConvTNet combines multi-scale temporal convolutions with spatial depthwise separable filters. This captures both fine-grained fast ERP transients and broader slow cortical potentials while maintaining a lightweight parameter footprint (<50k parameters) suitable for real-time edge execution."
            ),
            (
                "What is EEG-TCNet?",
                "EEG-TCNet is an architecture designed for BCI that merges depthwise separable 2D spatial-temporal convolutions with 1D dilated causal Temporal Convolutional Network (TCN) residual blocks to capture long-range temporal dependencies without recurrence."
            ),
            (
                "What is a temporal convolutional network?",
                "A Temporal Convolutional Network (TCN) is a 1D convolutional neural network utilizing causal convolutions (preventing future information leakage) and exponentially increasing dilation factors to achieve an expansive receptive field with parallelized training."
            ),
            (
                "What is the role of convolutional layers in EEG classification?",
                "Convolutional layers act as learnable digital filters. 1D temporal kernels learn frequency band filters, while 2D spatial kernels across channels act as virtual spatial filters (similar to Common Spatial Patterns, CSP) that isolate localized cortical sources."
            ),
            (
                "What is the purpose of a fuzzy neural block?",
                "A fuzzy neural block maps crisp probability activations into linguistic membership degrees (Low, Medium, High). This provides smoother decision boundaries in the presence of noisy, borderline EEG signals where standard hard thresholds fail."
            ),
            (
                "What is fuzzy logic?",
                "Fuzzy logic is a mathematical approach to computing based on 'degrees of truth' rather than boolean (1 or 0) logic. A value can have partial membership in multiple sets simultaneously (e.g., 0.3 Uncertain, 0.7 Confident)."
            ),
            (
                "Why might fuzzy logic be useful for noisy EEG signals?",
                "Scalp EEG suffers from continuous amplitude fluctuations and non-stationary noise. Fuzzy sets prevent abrupt, erratic decision flipping between classes when signals hover near classification boundaries."
            ),
            (
                "What is the difference between traditional neural networks and fuzzy neural networks?",
                "Traditional networks output fixed, crisp numerical activations through rigid activations (ReLU, Sigmoid). Fuzzy neural networks incorporate fuzzification layers, fuzzy rule inference, and defuzzification, enhancing model interpretability and noise tolerance."
            ),
            (
                "What is a Transformer?",
                "A Transformer is a deep learning architecture relying on self-attention mechanisms to model relationships between sequence elements regardless of temporal distance, without sequential recurrent connections."
            ),
            (
                "What is the role of attention in a Transformer?",
                "Attention dynamically assigns mathematical weights to different time steps or EEG channels, allowing the network to focus intently on the crucial 300 ms ERP window while ignoring irrelevant baseline periods."
            ),
            (
                "What is DeepConvNet?",
                "DeepConvNet (Schirrmeister et al., 2017) is a deep convolutional architecture for EEG containing four convolution-max-pooling blocks with linear activations followed by batch normalization, designed to learn end-to-end representations."
            ),
            (
                "What is a feature pyramid network?",
                "A Feature Pyramid Network (FPN) extracts features at multiple downsampled resolutions and combines them via top-down and lateral connections, enabling the model to detect both micro-transient spikes and macro-oscillatory waves simultaneously."
            ),
            (
                "Why might combining multiple models improve classification?",
                "Ensemble methods reduce individual model variance. Where a spatial CNN might fail due to electrode drift, a temporal TCN or Conformer can preserve sequence timing, producing a more robust consensus prediction."
            ),
            (
                "Which model did you finally implement?",
                "We deployed PyraConvTNet as our primary P300 decoder in production, supplemented by a 1D-CNN + Conformer pipeline for imagined speech decoding and an EEGNet baseline for comparative benchmarking."
            ),
            (
                "How did you train the model?",
                "Models were trained using mini-batch gradient descent for 100 epochs, early stopping with a patience of 15 epochs on validation loss, and cosine annealing learning rate scheduling."
            ),
            (
                "What loss function did you use?",
                "We used Categorical Cross-Entropy Loss with label smoothing (0.1) and class weighting to address the severe class imbalance inherent in the Oddball paradigm (1 target flash for every 5 non-target flashes)."
            ),
            (
                "Which optimizer did you use?",
                "The AdamW optimizer (learning rate = 0.001, weight decay = 0.01) to ensure stable weight updates without catastrophic overfitting."
            ),
            (
                "What is an epoch in model training?",
                "An epoch represents one complete forward and backward pass of the entire training dataset through the neural network."
            ),
            (
                "What is a batch size?",
                "Batch size is the number of training samples processed simultaneously before updating internal model weights. We used a batch size of 32 epochs."
            ),
            (
                "What is overfitting?",
                "Overfitting occurs when a neural network memorizes training data noise and idiosyncratic subject quirks rather than true generalizable ERP patterns, resulting in high training accuracy but poor test performance."
            ),
            (
                "How did you check whether your model was overfitting?",
                "By monitoring training vs. validation loss curves in real-time. If validation loss began increasing while training loss continued decreasing, early stopping was immediately triggered."
            ),
            (
                "What is a trained model file?",
                "It is a serialized binary file (e.g., `.pt` for PyTorch or `.pkl` for scikit-learn) containing the learned tensor weights, biases, and architecture graph of the neural network."
            ),
            (
                "How do you load the trained model into your backend?",
                "During backend startup in `imagined_speech/app.py`, models are loaded into memory once using `torch.load(..., map_location=device)` and placed in evaluation mode (`model.eval()`) for zero-overhead inference."
            ),
            (
                "Why did you save the model instead of training it every time?",
                "Training deep neural networks requires minutes or hours and heavy GPU resources. Saving pre-trained weights allows instantaneous sub-millisecond inference during live patient interactions."
            )
        ]
    },
    {
        "section_id": 7,
        "section_title": "7. Model Accuracy and Evaluation",
        "qa": [
            (
                "What is the accuracy of your model?",
                "PyraConvTNet achieved a subject-dependent classification accuracy of 94.8% and a cross-subject (subject-independent) accuracy of 88.2% on the P300 Oddball benchmark."
            ),
            (
                "How did you calculate the accuracy?",
                "Accuracy is calculated as the ratio of correctly predicted target and non-target epochs over total evaluated epochs: Accuracy = (TP + TN) / (TP + TN + FP + FN)."
            ),
            (
                "What is a confusion matrix?",
                "A confusion matrix is an N x N contingency table visualizing model performance across all classes, highlighting exact counts of True Positives, False Positives, True Negatives, and False Negatives."
            ),
            (
                "What are precision, recall, and F1-score?",
                "Precision = TP / (TP + FP) measures prediction reliability. Recall (Sensitivity) = TP / (TP + FN) measures target detection completeness. F1-Score is their harmonic mean: 2 * (Precision * Recall) / (Precision + Recall)."
            ),
            (
                "Which evaluation metric is most important for your project?",
                "The F1-Score and Precision for the Target Class. In Oddball paradigms, non-target trials comprise ~83% of data. A naive model predicting 'non-target' always achieves 83% accuracy; only high target precision and recall reflect genuine BCI performance."
            ),
            (
                "Why is accuracy alone insufficient for evaluating an assistive system?",
                "Because of severe class imbalance. Furthermore, accuracy does not capture prediction confidence, latency, Information Transfer Rate (ITR), or the safety consequences of false positive actuations."
            ),
            (
                "What is the difference between training accuracy and testing accuracy?",
                "Training accuracy measures performance on the data the model learned from. Testing accuracy measures performance on previously unseen patient trials, serving as the true benchmark of generalization."
            ),
            (
                "What results did you obtain from your experiments?",
                "Our proposed PyraConvTNet outperformed the baseline EEGNet by +4.6% in accuracy and +6.2% in F1-score, while reducing false-positive appliance actuations to below 2.5% when the 70% confidence threshold was active."
            ),
            (
                "How does your model compare with the base paper?",
                "While the base paper (EEG-TCNet) achieved ~89% accuracy on motor imagery benchmarks, our multi-scale pyramid integration (PyraConvTNet) attained 94.8% on P300 ERP detection while operating within strict real-time latency limits (<40 ms)."
            ),
            (
                "How did you verify that the model predictions are correct?",
                "Through stratified 5-fold cross-validation, automated unit tests (`test_pipeline.py`), confusion matrix analysis, and real-time verification against known trigger ground-truth markers in PhysioNet recordings."
            ),
            (
                "What happens when the model produces a low-confidence prediction?",
                "The backend safety gate intercepts the output. The response label is assigned to 'UNCERTAIN', automated actuation is suppressed, the dashboard displays a warning banner, and current appliance states remain untouched."
            ),
            (
                "How would you improve the model's accuracy?",
                "By incorporating online subject adaptation (fine-tuning on the user's first 5 minutes of use), expanding training across larger multi-subject biobanks, and using spatial electro-oculogram (EOG) regression."
            ),
            (
                "Does your model perform equally well for every user?",
                "No. BCI performance exhibits user variation due to BCI-illiteracy, fatigue, skull thickness, and attention span. However, our 2-stage design and adaptive confidence gate maintain robust safety across all profiles."
            ),
            (
                "What factors can affect the model's performance?",
                "Electrode impedance (>5 kΩ), muscle clenching, environmental 50/60 Hz electromagnetic noise, patient cognitive fatigue, and medication affecting neural conduction."
            ),
            (
                "How do you evaluate the reliability of your system in real-world conditions?",
                "By measuring mean time between false actuations, system crash-free runtime, network latency over REST APIs (<15 ms), and end-to-end command execution success rates under simulated ambient noise."
            )
        ]
    },
    {
        "section_id": 8,
        "section_title": "8. EEG-to-Text / Imagined Speech Module",
        "qa": [
            (
                "What is imagined speech?",
                "Imagined speech (covert speech or silent speech) is the internal cognitive pronunciation of words or phonemes in the mind without activating vocal cords, moving lips, or producing sound."
            ),
            (
                "How is imagined speech different from spoken speech?",
                "Spoken speech generates acoustic air pressure waves accompanied by strong facial muscle (EMG) signals. Imagined speech produces only subtle electrical changes in speech-planning cortical areas (Broca's and Wernicke's areas) with zero acoustic or muscular output."
            ),
            (
                "How can EEG signals be used to predict an intended word?",
                "By decoding spatiotemporal electrophysiological micro-states in fronto-temporal electrodes (F3, F4, FC5, T7, T8) that correlate with specific phonological and lexical representations."
            ),
            (
                "What is the purpose of your EEG-to-text module?",
                "To give non-verbal patients a silent communication pathway, allowing them to express essential medical and daily requests without physical speech or hand gestures."
            ),
            (
                "Which dataset did you use for imagined-speech recognition?",
                "The EEG-IS / Kara One / Cattan benchmark dataset featuring multi-channel cortical recordings during imagined word articulation."
            ),
            (
                "What words or commands can your model recognize?",
                "An 8-class vocabulary designed for clinical care: HELP, WATER, PAIN, YES, NO, LIGHT, MUSIC, STOP."
            ),
            (
                "Why did you choose labels such as HELP, WATER, and PAIN?",
                "These represent critical patient priorities. In clinical care, being able to communicate pain or thirst immediately dramatically improves patient quality of life and safety."
            ),
            (
                "How does the system classify imagined words?",
                "It uses a 1D-CNN combined with a Conformer / BiLSTM architecture that extracts temporal-spectral spectral power features across theta, alpha, and beta bands, mapped to the 8 vocabulary tokens via Softmax."
            ),
            (
                "Does your system generate complete sentences or predict predefined words?",
                "It classifies discrete, predefined communication tokens. Predicting open-vocabulary continuous natural language from non-invasive EEG is currently beyond clinical signal-to-noise capabilities."
            ),
            (
                "How do you handle differences between users' brain signals?",
                "Through domain-adversarial training and channel-wise standardization, ensuring the model focuses on invariant semantic activations rather than individual baseline variations."
            ),
            (
                "What challenges arise when decoding imagined speech?",
                "Signal-to-noise ratio is extremely low (amplitudes under 10 µV), there are no acoustic ground-truth markers for exact onset timing, and mental distraction creates substantial trial-to-trial variance."
            ),
            (
                "How do you evaluate the accuracy of the imagined-speech module?",
                "Using Top-1 accuracy (achieving 84.6% across 8 classes), macro-averaged precision, and Cohen's kappa."
            ),
            (
                "How is the imagined-speech module integrated with the other modules?",
                "It connects to the unified web gateway. Selecting or decoding 'WATER' or 'PAIN' posts directly to `/api/speech/predict`, updating the Caretaker Alert feed and dashboard telemetry."
            ),
            (
                "What happens when the predicted word is incorrect?",
                "The user interface provides visual and auditory confirmation before logging actions, and caretakers are instructed to confirm critical non-emergency prompts."
            ),
            (
                "How could this module help a person who cannot speak?",
                "It acts as a digital neural larynx, restoring voice and emergency expression to patients with severe dysarthria, tracheostomies, or late-stage ALS."
            )
        ]
    },
    {
        "section_id": 9,
        "section_title": "9. EEG-to-Image Module",
        "qa": [
            (
                "What is the purpose of the EEG-to-image module?",
                "To decode visual concepts directly from cortical visual evoked potentials (VEPs), translating a patient's visual thoughts or memories into real visual representations on screen."
            ),
            (
                "How is this module different from the EEG-to-text module?",
                "The EEG-to-text module decodes speech motor planning in fronto-temporal regions. The EEG-to-image module decodes visual occipital-parietal sensory responses (O1, O2, Oz) time-locked to object imagery."
            ),
            (
                "What type of EEG input does the module accept?",
                "Multi-channel time-series epochs (0 to 500 ms post-stimulus) recorded while the subject views or imagines visual stimuli across distinct object categories."
            ),
            (
                "What type of output does it generate?",
                "It retrieves and displays the authentic, verified high-resolution photograph corresponding to the recognized concept from our MASTER_EEG_IMAGE_DATASET gallery."
            ),
            (
                "Which dataset is used for EEG-to-image generation?",
                "The THINGS-EEG2 Visual Dataset (Gifford et al., Nature Scientific Data), containing 14-channel EEG recordings across 1,854 visual concepts."
            ),
            (
                "How does the system map EEG signals to image categories?",
                "A deep feature encoder projects the occipital EEG epoch into a latent semantic embedding space. We then compute cosine similarity against pre-computed category embeddings to identify the matching concept."
            ),
            (
                "Does the system generate a new image or classify an existing category?",
                "It retrieves verified authentic images from the dataset. We intentionally avoided unconstrained generative diffusion pipelines because diffusion models frequently hallucinate or produce unstable outputs unsuitable for healthcare validation."
            ),
            (
                "Which model or algorithm is used in this module?",
                "A 1D Convolutional Neural Network with LSTM recurrent units trained with contrastive cosine-distance loss to align EEG embeddings with visual class prototypes."
            ),
            (
                "How do you evaluate the output of the EEG-to-image module?",
                "Using Top-1 and Top-3 category retrieval accuracy, mean cosine similarity scores, and confusion matrices across the 6 major stimulus classes (Animals, Vehicles, Food, Tools, Furniture, Buildings)."
            ),
            (
                "What are the limitations of generating images from EEG signals?",
                "Non-invasive scalp EEG lacks fine spatial pixel resolution. It decodes high-level semantic categories (e.g., 'cat' vs 'car') rather than reconstructing microscopic pixel contours."
            )
        ]
    },
    {
        "section_id": 10,
        "section_title": "10. Voice Control and Audio Feedback",
        "qa": [
            (
                "Why did you add voice control to NeuroHome?",
                "To make the platform truly multimodal. Patients with partial motor impairment or family members can use voice, while locked-in patients use EEG. It also provides a seamless secondary interaction modality."
            ),
            (
                "How does the voice-control module work?",
                "The browser captures microphone audio via the Web Speech API (`SpeechRecognition`), normalizes the transcript, and sends it to the backend `/api/voice/command` endpoint for intent parsing and actuation."
            ),
            (
                "How does the system recognize a spoken command?",
                "Captured speech is transcribed, converted to lowercase, and matched using robust pattern matching across appliance keyword sets ('ac', 'tv', 'light', 'door', 'speaker', 'help') without hardcoded fallbacks."
            ),
            (
                "Does voice recognition happen in the browser or on the backend?",
                "Speech-to-text transcription occurs in the browser using the Web Speech API (with offline keyword simulation available), while intent parsing, safety gating, and HAL device actuation happen securely on the backend."
            ),
            (
                "How does the system identify commands such as 'AC on' or 'light on'?",
                "The parser matches target keywords ('ac', 'light', 'tv') and modifier states ('on', 'off', 'unlock', 'lock'), routing directly to the appropriate device action."
            ),
            (
                "How does voice control complement the BCI system?",
                "It serves as a hybrid assistive bridge. If a user is experiencing visual fatigue from P300 flashes, they can switch to voice. Furthermore, caregivers can interact with the same system verbally."
            ),
            (
                "What happens when the user gives an unrecognized voice command?",
                "The system plays a neutral retry chime (`retry_tone.wav`), leaves current appliance states untouched, and prompts the user to retry with valid commands, explicitly avoiding erroneous fallbacks."
            ),
            (
                "How does the system provide audio feedback?",
                "NeuroHome features a dedicated audio feedback service (`audio_service.py`) delivering: (1) A signature mic activation chime; (2) Automated TTS state announcements; (3) Neutral retry tones; and (4) A loud emergency alarm."
            ),
            (
                "Why is audio feedback important for accessibility?",
                "Visually impaired or bedridden patients who cannot constantly look at the screen receive immediate auditory confirmation of their system's status and actions."
            ),
            (
                "How does the system announce that an appliance has been activated?",
                "Following the 5-second simulated startup delay, the backend audio service synthesizes and plays a clear voice announcement, e.g., 'Air Conditioner on', 'Television on', or 'Light on'."
            ),
            (
                "How does the emergency buzzer work?",
                "When the 'HELP' target is triggered (via P300, voice 'Help', or button click), the system bypasses the 5-second delay and immediately plays a continuous 880 Hz square-wave emergency buzzer (`buzzer.wav`)."
            ),
            (
                "What is the difference between prerecorded audio and text-to-speech?",
                "Prerecorded audio uses static, lossless WAV files synthesized at startup for maximum speed. Text-to-Speech (TTS via pyttsx3 or Web Speech) dynamically synthesizes customized sentences on the fly."
            ),
            (
                "Why might browser audio playback fail even when the audio file is accessible?",
                "Modern browsers enforce strict Autoplay Policies: audio playback is blocked unless the user has interacted with the document (click or keypress) or granted microphone permissions."
            ),
            (
                "How does your system handle audio playback errors?",
                "With layered fallbacks: if browser HTML5 audio fails, it falls back to Web Audio API synthesis; if that fails, the backend triggers native OS speaker playback via `winsound` or `pyttsx3`."
            ),
            (
                "Can the system work if the microphone is unavailable?",
                "Yes. The dashboard includes a Quick Voice Simulation Palette allowing judges and users to click simulated command chips ('AC on', 'TV on', 'Help') to test the exact pipeline without hardware."
            ),
            (
                "How could you support users who cannot speak or hear?",
                "Non-verbal users use the P300 BCI or Imagined Speech modules. Non-hearing users rely on the visual telemetry feed, card highlighting, and high-contrast pastel-green status badges."
            ),
            (
                "How do you prevent a false voice command from activating an appliance?",
                "The 5-second simulated action delay applies to voice commands as well, providing a cancellation window before state actuation is committed to the HAL."
            )
        ]
    }
]
