# viva_part1.py: Questions 1 to 90 (Sections 1 to 5)

SECTIONS_PART1 = [
    {
        "section_id": 1,
        "section_title": "1. Basic Project Questions",
        "qa": [
            (
                "What is the title of your project?",
                "The project is titled 'NeuroHome: Multimodal Brain-Computer Interface (BCI) & Assistive Smart-Home Controller for Motor-Impaired Individuals'."
            ),
            (
                "What is NeuroHome?",
                "NeuroHome is an end-to-end assistive technology platform that allows individuals with severe motor disabilities (such as ALS, quadriplegia, or spinal cord injury) to control household appliances and communicate emergency needs using brain signals (P300 ERP), imagined speech decoding, and hands-free voice commands."
            ),
            (
                "What is the main objective of your project?",
                "The primary objective is to restore daily autonomy, environmental control, and safety for locked-in or paralyzed patients by translating non-invasive EEG signals into physical smart-home actuations with high accuracy, low latency, and robust safety guardrails."
            ),
            (
                "What problem are you trying to solve?",
                "People suffering from neurodegenerative conditions or severe paralysis cannot operate conventional physical switches, touchscreens, or smartphone apps, and many cannot reliably speak to voice assistants. NeuroHome solves this isolation by providing a direct neural pathway to control appliances without requiring muscle movement."
            ),
            (
                "Why did you choose this project?",
                "Assistive healthcare engineering offers profound social impact. By bridging neuroscience, deep learning, and IoT hardware abstraction, we wanted to build a practical university-grade prototype that provides real, tangible independence to locked-in patients rather than just theoretical simulations."
            ),
            (
                "What is the motivation behind developing NeuroHome?",
                "According to the WHO, millions of individuals live with significant physical disabilities. Most smart-home technologies assume able-bodied vocal or physical interaction. NeuroHome was motivated by the urgent clinical need for inclusive, multimodal assistive systems that adapt to varying levels of patient capability."
            ),
            (
                "Who are the intended users of your system?",
                "Primary users are individuals with severe motor impairments, including patients with Amyotrophic Lateral Sclerosis (ALS), cerebral palsy, brainstem stroke, locked-in syndrome, and high-level spinal cord injuries. Secondary users include elderly bedridden individuals and healthcare caretakers."
            ),
            (
                "How does your project help people with physical disabilities?",
                "It enables completely hands-free and speech-free environmental control. Patients can gaze at visual stimuli to toggle lights, adjust air conditioning, control entertainment, unlock doors, or trigger immediate emergency assistance simply through their neural electrical patterns."
            ),
            (
                "What is the significance of brain-computer interface technology?",
                "BCI is the only technology that bypasses the peripheral nervous system and physical muscular pathways entirely, establishing a direct, bidirectional communication channel between the human brain and external digital or robotic systems."
            ),
            (
                "What is the main contribution of your project?",
                "Our project introduces three core innovations: (1) A hierarchical 2-stage BCI control pipeline that reduces visual cognitive fatigue; (2) An automated safety verification guard that suppresses commands when ML confidence falls below 70%; and (3) A Hardware Abstraction Layer (HAL) supporting both pure software simulation and physical ESP32 microcontroller actuation."
            ),
            (
                "What are the major modules in your project?",
                "NeuroHome comprises 6 key modules: (1) P300 Oddball ERP Appliance Controller; (2) Hierarchical 2-Stage Sub-Command Matrix; (3) EEG Imagined-Speech Decoder; (4) Thought-to-Image Concept Retrieval; (5) Hardware Abstraction Layer (HAL with ESP32/Simulation modes); and (6) Modern Healthcare Web Gateway & Caretaker Alert System."
            ),
            (
                "What are the inputs and outputs of your system?",
                "Inputs: Non-invasive scalp EEG signals (microvolt time-series data across 14 to 64 channels), optional microphone voice audio, and user gaze events. Outputs: Appliance power states (ON/OFF), AC temperature/fan settings, electronic door lock actuations, loud emergency buzzers, synthesized text-to-speech feedback, and visual dashboard telemetry."
            ),
            (
                "What is the scope of your project?",
                "The scope encompasses non-invasive EEG signal processing, neural network classification (PyraConvTNet and EEG-TCNet architectures), a dual-mode HAL (simulation vs hardware serial), full-duplex REST API gateway, voice activation, and an accessible, responsive pastel-green clinical dashboard."
            ),
            (
                "What makes your project different from an ordinary smart-home system?",
                "Ordinary smart homes (e.g., Alexa, Google Home) demand clear verbal speech or physical finger taps, failing motor-impaired and non-verbal users. NeuroHome accepts direct neural signals, incorporates a safety confidence filter, provides two-stage granular control, and features an instant, fail-safe medical emergency buzzer."
            ),
            (
                "What is the expected real-world impact of your project?",
                "NeuroHome drastically reduces caregiver dependency, lowers the cost of continuous nursing supervision, enhances patient dignity and mental well-being, and provides a validated prototype framework for hospitals, assisted-living facilities, and smart rehabilitation homes."
            ),
            (
                "What is the current status of the project?",
                "It is a fully functioning, end-to-end integrated research prototype with complete backend APIs, unit/integration test suites, HAL simulation, authentic stimulus dataset retrieval, and a connected pastel-green web interface."
            )
        ]
    },
    {
        "section_id": 2,
        "section_title": "2. Problem Statement and Existing System",
        "qa": [
            (
                "What is the exact problem statement of your project?",
                "To design, develop, and evaluate a robust, multimodal, and safe Brain-Computer Interface smart-home control system that translates non-invasive EEG signals and speech intents into reliable home appliance actuations while eliminating false triggers through confidence calibration."
            ),
            (
                "What are the limitations of existing smart-home systems?",
                "Existing consumer smart-home ecosystems rely on physical switches, mobile touchscreens, or cloud voice assistants. They suffer from high ambient noise failure, lack neural input modalities, have no confidence-gated safety mechanisms, and do not accommodate non-verbal or paralyzed individuals."
            ),
            (
                "Why are conventional switches difficult for some users?",
                "Patients with quadriplegia, ALS, or severe neuromuscular dystrophies lack motor control in their upper limbs. Reaching for a wall switch or holding a remote control is physically impossible."
            ),
            (
                "How do existing assistive systems control home appliances?",
                "Existing assistive tools use sip-and-puff tubes, eye-tracking cameras, or chin joysticks. However, mechanical devices require residual muscle movement and tire the user, while optical eye-trackers lose calibration under varying room lighting or pupil fatigue."
            ),
            (
                "What are the limitations of voice-controlled systems?",
                "Voice assistants require clear pronunciation, consistent pitch, and quiet environments. They fail when patients suffer from dysarthria or respiratory weakness, and cannot function if the user is intubated or completely non-verbal."
            ),
            (
                "Why is voice control alone insufficient for some users?",
                "Many motor-impaired individuals experience progressive speech loss (e.g., bulbar-onset ALS). Relying exclusively on voice leaves patients stranded as their condition deteriorates."
            ),
            (
                "What are the limitations of traditional brain-computer interfaces?",
                "Traditional BCIs often have low Information Transfer Rates (ITR), exhibit high latency, require dozens of repetitive flashes causing cognitive fatigue, lack safety guardrails for misclassifications, and fail when hardware controllers are absent."
            ),
            (
                "What research paper did you use as your base paper?",
                "We referenced foundational literature on Temporal Convolutional Networks and Feature Pyramids for EEG Decoding, specifically inspired by 'EEG-TCNet: An Accurate Temporal Convolutional Network for Brain-Computer Interfaces' (Ingolfsson et al., IEEE TBME / IEEE BIOCAS) and multi-scale ERP architectures."
            ),
            (
                "What is the title of your base paper?",
                "The core reference framework is 'EEG-TCNet: An Accurate and Lightweight Temporal Convolutional Network for Brain-Computer Interface Applications' alongside hierarchical P300 Speller paradigms."
            ),
            (
                "What problem does the base paper address?",
                "The base paper addresses the computational complexity and temporal latency of standard RNN/LSTM models by using dilated causal 1D convolutions to capture long-range temporal EEG dynamics with high accuracy and small parameter footprints."
            ),
            (
                "What methodology does the base paper use?",
                "It employs depthwise separable temporal and spatial convolutions combined with residual dilated temporal blocks to classify motor imagery and ERP brainwave time-series."
            ),
            (
                "What are the limitations of the base paper?",
                "The base paper is limited to offline, standalone algorithmic classification on isolated benchmark datasets. It does not provide real-time smart home integration, hardware abstraction, safety confidence thresholds, or a two-stage user interface."
            ),
            (
                "What improvements have you made over the base paper?",
                "We engineered PyraConvTNet with multi-scale feature pyramids, incorporated a real-time safety confidence gate (blocking executions below 70%), built a hierarchical 2-stage control matrix, added voice wake-up modalities, and integrated a complete simulation-ready Hardware Abstraction Layer."
            ),
            (
                "What is the novelty of your proposed system?",
                "The novelty lies in: (1) Multimodal neural-voice fusion; (2) A 2-stage hierarchical BCI architecture reducing target crowding; (3) Real-time confidence-gated safety; and (4) Authentic dataset image retrieval for thought-to-image visualization without generative hallucination."
            ),
            (
                "How will you demonstrate that your proposed system improves on the base paper?",
                "Through comparative empirical metrics (achieving >94% P300 target detection), reduced false-actuation rates via the confidence guard, zero-delay emergency dispatch, and end-to-end system validation across latency, usability, and stability benchmarks."
            ),
            (
                "Why is safety verification crucial in BCI applications?",
                "A false positive in entertainment is merely annoying, but a false positive on an electric stove, door lock, or medical alarm can cause severe injury or property damage. Safety confidence gating is paramount."
            )
        ]
    },
    {
        "section_id": 3,
        "section_title": "3. Brain-Computer Interface (BCI)",
        "qa": [
            (
                "What is a brain-computer interface?",
                "A Brain-Computer Interface (BCI) is a direct hardware and software communication system that monitors brain activity, decodes user intentions through computational algorithms, and translates them into control signals for external computers or physical devices."
            ),
            (
                "How does a BCI work?",
                "A BCI operates in four sequential stages: (1) Signal Acquisition (recording electrical brain activity via scalp electrodes); (2) Preprocessing (filtering noise and removing ocular/muscular artifacts); (3) Feature Extraction & Classification (decoding patterns using deep learning); and (4) Device Actuation (sending control commands to appliances or displays)."
            ),
            (
                "What is the role of EEG in a BCI?",
                "EEG acts as the sensory transducer. It records post-synaptic dendritic currents of cortical pyramidal neurons through scalp sensors, providing millisecond-accurate electrical time-series data."
            ),
            (
                "What does EEG stand for?",
                "EEG stands for Electroencephalography ('electro' for electrical activity, 'encephalo' for brain, and 'graphy' for recording/writing)."
            ),
            (
                "How are EEG signals generated?",
                "When thousands of pyramidal neurons in the cerebral cortex fire synchronously in response to thoughts or sensory stimuli, their summed excitatory and inhibitory post-synaptic potentials propagate through the brain tissue, skull, and scalp, creating measurable microvolt fluctuations."
            ),
            (
                "How are EEG signals collected?",
                "They are acquired using silver/silver-chloride (Ag/AgCl) electrode caps placed on the scalp according to standardized international arrangements (such as the 10-20 or 10-10 electrode system) with conductive gel or dry-contact pins."
            ),
            (
                "What is the difference between invasive and non-invasive BCI?",
                "Invasive BCIs require surgical craniotomy to place microelectrode arrays directly on or inside the cerebral cortex (e.g., Neuralink, Utah array), carrying infection risks. Non-invasive BCIs record signals safely from the scalp surface without surgery, making them ideal for practical assistive home deployment."
            ),
            (
                "Why did you choose EEG instead of another brain-signal acquisition method?",
                "Compared to fMRI or MEG, EEG equipment is portable, low-cost, wearable, safe, and offers high temporal resolution (sub-millisecond sampling), which is essential for real-time appliance control."
            ),
            (
                "What are the advantages of EEG-based systems?",
                "High temporal precision, zero surgical risk, non-invasiveness, relative affordability, commercial headset availability (e.g., Emotiv, OpenBCI), and rich signal dynamics across frequency bands (delta, theta, alpha, beta, gamma)."
            ),
            (
                "What are the limitations of EEG-based systems?",
                "Low spatial resolution (due to volume conduction through the skull), low signal-to-noise ratio (microvolt amplitudes vulnerable to electromagnetic interference), and vulnerability to ocular/muscular motion artifacts."
            ),
            (
                "What is a brain signal in your project?",
                "In NeuroHome, a brain signal refers to time-locked Event-Related Potentials (specifically the positive voltage deflection known as the P300 peak) elicited by sensory stimulation, as well as oscillatory imagined speech EEG patterns."
            ),
            (
                "How does your system convert EEG signals into meaningful commands?",
                "Raw EEG traces are band-pass filtered (0.1–30 Hz), segmented into 800 ms stimulus-locked epochs, normalized, and fed into deep neural network models (PyraConvTNet / Conformer) that output a probability distribution over target appliance classes."
            ),
            (
                "Can the system work without a physical EEG headset?",
                "Yes. For clinical reviews, defense demonstrations, and testing, NeuroHome features a complete Hardware Abstraction Layer (HAL) with Pure Simulation Mode and pre-loaded clinical dataset trials from PhysioNet and THINGS-EEG2."
            ),
            (
                "What happens if the EEG signal is noisy?",
                "Our preprocessing pipeline applies digital band-pass filtering and baseline correction. Crucially, if ambient noise degrades prediction confidence below our 70% threshold, the safety guard classifies the output as 'UNCERTAIN' and prevents false actuation."
            ),
            (
                "How do you ensure reliable predictions from EEG signals?",
                "By combining cross-subject pre-training, multi-epoch averaging over repeated stimulus flash sequences, and strict confidence gating before sending control signals to the appliance layer."
            ),
            (
                "What is the typical amplitude of scalp EEG signals?",
                "Scalp EEG signals are extremely subtle, typically ranging from 10 to 100 microvolts (µV) in peak-to-peak amplitude, requiring high-gain differential amplification."
            )
        ]
    },
    {
        "section_id": 4,
        "section_title": "4. P300-Based Appliance Control",
        "qa": [
            (
                "What is a P300 signal?",
                "The P300 is an endogenous Event-Related Potential (ERP) characterized by a positive voltage deflection in the parietal-central scalp region occurring approximately 300 milliseconds after the presentation of a rare, unexpected, or target stimulus."
            ),
            (
                "Why is P300 used in your project?",
                "P300 requires minimal cognitive training compared to motor imagery. As long as the user can pay attention to their desired appliance icon when it flashes, the brain naturally and unconsciously produces the P300 spike."
            ),
            (
                "How is a P300 response generated?",
                "Through the 'Oddball Paradigm'. When a stream of standard events is interspersed with rare target events, the cognitive recognition of the attended target triggers neural synchronization in the parietal cortex, producing the positive wave."
            ),
            (
                "What is the P300 speller paradigm?",
                "Invented by Farwell and Donchin (1988), it arranges options in a matrix and flashes rows and columns pseudo-randomly. When the cell containing the user's intended target flashes, a P300 peak is recorded, identifying the intersection."
            ),
            (
                "What is the difference between P300 and motor imagery?",
                "P300 is an involuntary reactive response to external sensory flashes requiring almost zero training. Motor imagery relies on voluntary mental imagination of physical movement (e.g., imagining moving the left hand) and requires days or weeks of user biofeedback training."
            ),
            (
                "How does the user select an appliance using P300?",
                "The user looks at the appliance card on the screen (e.g., TV or Light). The system runs visual flash stimulation across the cards. When the desired card flashes, the user's brain generates a P300 peak, which the model decodes to select the device."
            ),
            (
                "How does the system identify the intended appliance?",
                "The deep learning model calculates class probabilities for all epoch windows time-locked to each card's flash. The card that consistently elicits the highest P300 amplitude across flash cycles is identified as the intended target."
            ),
            (
                "How does the system identify the requested action?",
                "In our 2-Stage Hierarchical BCI, Stage 1 identifies the target device (e.g., TV). Once selected, Stage 2 immediately opens a granular sub-command matrix presenting specific actions (e.g., News, Sports, Volume +, OFF)."
            ),
            (
                "How do you control an appliance after detecting the user's intention?",
                "The decoded target ID is transmitted via HTTP POST to the backend `/api/appliances/trigger` endpoint, which notifies the HAL controller, highlights the UI, begins a 5-second simulated startup delay, and plays automated voice confirmation."
            ),
            (
                "How do you distinguish between an ON command and an OFF command?",
                "Through Stage 2 fine-control options. For discrete appliances like Light and Door, users select explicit sub-commands: '💡 ON' vs '🌑 OFF' or '🔓 UNLOCK' vs '🔒 LOCK'."
            ),
            (
                "What happens when the system predicts the wrong appliance?",
                "Thanks to the 5-second startup delay, the user or caregiver has a safety buffer to observe the highlighted card and cancel the action or trigger an override before physical actuation occurs."
            ),
            (
                "What is the role of the confidence threshold?",
                "It serves as a software safety governor. Predictions with confidence below 70% (0.70) are rejected as 'UNCERTAIN', preventing ambiguous neural spikes from switching appliances."
            ),
            (
                "Why is a confidence threshold necessary?",
                "Assistive home technologies interact with real environments. Operating heaters, locks, or alarms on weak or noisy neural predictions poses unacceptable safety hazards."
            ),
            (
                "How does the system prevent accidental appliance activation?",
                "By combining: (1) Multi-cycle flash repetition; (2) The 70% confidence threshold safety guard; (3) The 5-second pre-execution delay; and (4) Visual and auditory confirmation cues."
            ),
            (
                "Can the P300 module work for users who cannot speak?",
                "Yes, completely. P300 relies solely on visual attention and brainwave recognition; it does not require vocalization, head movement, or motor coordination."
            ),
            (
                "What is the difference between subject-dependent and subject-independent classification?",
                "Subject-dependent models are trained and tested on the exact same individual's data (yielding higher accuracy, ~94%). Subject-independent models are trained on a pool of diverse subjects and evaluated on a brand-new user without prior calibration."
            ),
            (
                "Why is subject-independent classification challenging?",
                "Every human brain possesses unique skull anatomy, cortical folding, electrode impedance, and latency characteristics, leading to significant inter-subject electrophysiological variance."
            ),
            (
                "How do you evaluate the performance of your P300 model?",
                "We evaluate using classification accuracy, Cohen's Kappa score, confusion matrices, Receiver Operating Characteristic (ROC-AUC), and Information Transfer Rate (ITR in bits/min)."
            ),
            (
                "What are the 6 targets on your P300 Smart Home dashboard?",
                "Five smart appliances: (1) Air Conditioner, (2) Electric Light, (3) Television, (4) Bluetooth Speaker, (5) Door Lock; plus one emergency target: (6) HELP / Caretaker Alarm."
            )
        ]
    },
    {
        "section_id": 5,
        "section_title": "5. EEG Dataset and Preprocessing",
        "qa": [
            (
                "Which dataset did you use for your project?",
                "We utilized three benchmark datasets: (1) PhysioNet BCI P300 Oddball ERP Dataset; (2) EEG-IS / Kara One 8-class Imagined Speech Dataset; and (3) THINGS-EEG2 Visual Concept Dataset."
            ),
            (
                "Why did you choose this dataset?",
                "These datasets are peer-reviewed, publicly validated benchmarks containing standardized channel montages, clean stimulus time-markers, and verified clinical subject trials."
            ),
            (
                "What is the source of your EEG dataset?",
                "PhysioNet (Goldberger et al.), OpenNeuro, and the Max Planck Institute for Human Cognitive and Brain Sciences (THINGS-EEG repository)."
            ),
            (
                "How many subjects are included in the dataset?",
                "The P300 benchmark dataset includes 10 clinical subjects, while the THINGS-EEG2 dataset contains dense recordings across 10 healthy participants evaluating visual stimuli."
            ),
            (
                "How many EEG channels does the dataset contain?",
                "The raw dataset supports up to 64 channels (Standard 10-20 layout). For lightweight wearable compatibility, we also evaluate a 14-channel subset (Emotiv montage: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4)."
            ),
            (
                "What is the sampling frequency of the EEG data?",
                "The raw EEG was sampled at 1000 Hz and downsampled to 250 Hz, preserving all clinical frequency bands while reducing computational complexity by 75%."
            ),
            (
                "What is an EEG channel?",
                "An EEG channel represents the differential voltage potential recorded between an active recording electrode placed on the scalp and a designated reference electrode (such as the earlobe or mastoid)."
            ),
            (
                "What is an EEG epoch?",
                "An epoch is a segmented time-slice of continuous multichannel EEG extracted relative to an external event trigger (e.g., from 100 ms pre-stimulus to 800 ms post-stimulus)."
            ),
            (
                "What are the target and non-target EEG trials?",
                "Target trials occur when the specific appliance the user wishes to select flashes. Non-target trials occur when any other non-selected appliance flashes."
            ),
            (
                "What preprocessing steps did you perform?",
                "Our preprocessing pipeline follows 5 steps: (1) Downsampling to 250 Hz; (2) 4th-order zero-phase Butterworth bandpass filtering (0.1–30 Hz); (3) 50 Hz notch filter for mains hum; (4) Baseline subtraction (-100 to 0 ms); and (5) Z-score amplitude normalization."
            ),
            (
                "Why is preprocessing necessary?",
                "Raw EEG has microvolt amplitudes contaminated by line noise (50/60 Hz), DC offset drift, cardiac signals (ECG), eye blinks (EOG), and muscle tension (EMG). Preprocessing isolates the neural ERP signal."
            ),
            (
                "What is a band-pass filter?",
                "A band-pass filter attenuates frequencies below a low-cutoff (0.1 Hz) and above a high-cutoff (30 Hz), preserving only the frequency window where P300 and speech ERPs reside."
            ),
            (
                "Why is filtering required for EEG signals?",
                "To remove high-frequency muscle artifacts (>30 Hz) and slow galvanic skin resistance drifts (<0.1 Hz), preventing the model from learning non-cerebral noise patterns."
            ),
            (
                "What are artifacts in EEG signals?",
                "Artifacts are unwanted electrical signals originating from non-cerebral sources, such as eye blinks, ocular saccades, head movements, chewing, and mains interference."
            ),
            (
                "How do eye blinks affect EEG signals?",
                "The human eyeball acts as an electrical dipole. Blinking creates massive electro-ocular potential spikes (>100 µV) in frontal channels (FP1, FP2, AF3, AF4) that easily drown out subtle brainwaves."
            ),
            (
                "How do you handle noisy or missing EEG data?",
                "Channels with signal variance exceeding 3 standard deviations are interpolated using spherical spline interpolation, or trials with uncharacteristic saturation are automatically rejected."
            ),
            (
                "How did you split your dataset into training and testing sets?",
                "We applied an 80/20 stratified split across trials, ensuring target and non-target class ratios remained balanced. For subject-independent validation, we used Leave-One-Subject-Out (LOSO) cross-validation."
            ),
            (
                "Why is data normalization used?",
                "Z-score normalization transforms channel amplitudes to zero mean and unit variance, preventing electrodes with naturally higher conductivity from dominating neural network gradient updates."
            ),
            (
                "What is feature extraction?",
                "It is the process of transforming high-dimensional raw time-series into distinctive mathematical descriptors (such as spatial covariances, wavelets, and temporal filter responses) that maximize class separability."
            ),
            (
                "What is the difference between training data and testing data?",
                "Training data is used by the optimizer to tune neural network weights. Testing data is held-out unseen data used solely to assess the model's true real-world generalization capability."
            ),
            (
                "How do you prevent data leakage?",
                "By performing all normalization, filtering, and scaling strictly inside the cross-validation folds using training statistics, ensuring zero information from test epochs leaks into training."
            ),
            (
                "How do you ensure that your model generalizes to unseen subjects?",
                "Through Leave-One-Subject-Out (LOSO) cross-validation, spatial dropout regularization, and batch normalization layers that force the network to learn invariant ERP topologies."
            ),
            (
                "What is baseline correction?",
                "Subtracting the average voltage of the pre-stimulus interval (-100 ms to 0 ms) from the entire epoch to eliminate baseline drift and establish a uniform voltage reference point."
            )
        ]
    }
]
