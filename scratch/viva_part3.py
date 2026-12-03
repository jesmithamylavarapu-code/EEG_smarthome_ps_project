# viva_part3.py: Questions 168 to 260 (Sections 11 to 15)

SECTIONS_PART3 = [
    {
        "section_id": 11,
        "section_title": "11. Smart-Home Features and Emergency Assistance",
        "qa": [
            (
                "Which appliances can your system control?",
                "NeuroHome controls: (1) Electric Lights; (2) Air Conditioner; (3) Television; (4) Bluetooth Speaker; (5) Electronic Door Lock; and (6) Emergency Siren / Caregiver Alert."
            ),
            (
                "What actions can the user perform on each appliance?",
                "Light: ON, OFF, 100% Bright, 50% Dim, 10% Night Mode. Door: LOCK, UNLOCK, View Camera, Guest Pass. AC: 16°C, 20°C, 22°C, 24°C Eco, Fan High, OFF. TV: News, Sports, Movies, Music, Vol +, Vol -, OFF. Speaker: Play, Pause, Next, Prev, Vol +, OFF. Help: Caregiver SOS, Medical SOS, Water Request, Silence."
            ),
            (
                "How does the AC temperature-control feature work?",
                "In Stage 2 of the AC interface, the user selects desired temperature presets (16°C to 24°C). The command updates the HAL virtual thermostat state and sends corresponding PWM/GPIO signals to the controller."
            ),
            (
                "How are appliance-specific commands represented in your system?",
                "As structured JSON payloads containing device key, action type, source modality (P300, Voice, or Direct Click), and execution timestamp."
            ),
            (
                "What is the purpose of the Help option?",
                "To give locked-in or bedridden individuals an instant, unblocked SOS distress signal to alert nurses or family members in case of medical crisis, pain, or falling."
            ),
            (
                "What happens when the user activates the emergency feature?",
                "The system bypasses the 5-second delay, activates the emergency buzzer sound (`buzzer.wav`), flashes the UI emergency card in pulsating red, logs an urgent dispatch entry, and updates the Caretaker feed."
            ),
            (
                "How does the system alert a caregiver or caretaker?",
                "Through auditory sirens, visual flashing banners on the dashboard, live notification websocket/polling updates, and an active dispatch logger."
            ),
            (
                "What happens when the user requests water?",
                "In the Imagined Speech or Stage 2 Help menu, selecting 'Water Request' announces 'Assistance request: drinking water' via audio and flags a high-priority bedside hydration task on the dashboard."
            ),
            (
                "How does the system handle emergency commands differently from ordinary commands?",
                "Ordinary appliance commands incur a 5-second safety delay and require >70% confidence. Emergency HELP commands bypass all delays, execute instantaneously at 0 ms delay, and sound the audible siren immediately."
            ),
            (
                "How do you prevent repeated or accidental emergency alerts?",
                "A debouncing timer prevents multiple triggers within 2 seconds, and a 'Silence Buzzer' sub-command is provided to acknowledge and mute the alarm once caregivers respond."
            ),
            (
                "Does the system control actual physical appliances or simulate their operation?",
                "It supports both. Through the Hardware Abstraction Layer (HAL), it operates in Pure Simulation Mode by default (enabling software demonstrations) and in ESP32 Mode when physical microcontrollers are connected."
            ),
            (
                "What is the difference between a software command and actual hardware actuation?",
                "A software command updates in-memory states and REST responses. Hardware actuation translates that command into physical electrical signals (e.g., pulling a GPIO pin HIGH/LOW to energize an electromechanical relay)."
            ),
            (
                "How could you integrate physical relays, microcontrollers, or IoT devices?",
                "Via the HAL controller's serial interface (`pyserial` on COM3/ttyUSB0 at 115200 baud) or MQTT/HTTP requests directed to an ESP32 controlling optocoupled relay modules."
            ),
            (
                "What safety precautions are needed before connecting real appliances?",
                "Optocoupler galvanic isolation, snubber circuits to protect against inductive relay spikes, physical fuses, emergency manual override switches, and the software confidence threshold."
            )
        ]
    },
    {
        "section_id": 12,
        "section_title": "12. System Architecture and Workflow",
        "qa": [
            (
                "Can you explain the overall architecture of NeuroHome?",
                "NeuroHome uses a 4-tier decoupled architecture: (1) Client Interface (Pastel-green SPA with Web Speech and Canvas visualizers); (2) API Gateway (FastAPI server managing sessions and routing); (3) Machine Learning Engine (PyTorch ERP and Speech decoders); and (4) Hardware Abstraction Layer (HAL managing virtual and ESP32 relays)."
            ),
            (
                "What are the major components of your architecture?",
                "The Frontend View Layer (`index.html`), Backend Controller Gateway (`app.py` / `server.py`), Audio Service (`audio_service.py`), Hardware Abstraction Layer (`hal_controller.py`), and Deep Learning Model Pipeline."
            ),
            (
                "Can you explain the complete workflow from input to output?",
                "User gazes at flashing appliance card -> Scalp electrodes capture microvolt EEG -> Preprocessing filters noise -> PyraConvTNet decodes P300 peak -> Confidence Gate verifies >70% -> API triggers 5s startup delay -> Audio announcement plays -> Device state switches in HAL -> Stage 2 sub-commands appear on UI."
            ),
            (
                "How do the frontend and backend communicate?",
                "Via asynchronous HTTP/REST JSON endpoints (`GET` for telemetry/status and `POST` for command actuations and speech recognition payloads)."
            ),
            (
                "What is the role of the frontend?",
                "To deliver a responsive, accessible visual stimulus interface, display live EEG waveform traces, render the 2-stage hierarchical cards, capture browser microphone speech, and provide visual feedback."
            ),
            (
                "What is the role of the backend?",
                "To process data, run PyTorch neural network inference, manage the Hardware Abstraction Layer, enforce safety confidence thresholds, and serve static assets."
            ),
            (
                "What is the role of the middleware or API layer?",
                "FastAPI's CORSMiddleware manages cross-origin resource sharing, while request validators ensure incoming JSON payloads contain valid confidence and device parameters."
            ),
            (
                "How does the system process a user request?",
                "The endpoint validates the payload, evaluates safety confidence, logs the telemetry event, triggers the HAL state transition, schedules asynchronous audio synthesis, and returns a JSON response."
            ),
            (
                "How are predictions passed from the model to the user interface?",
                "The model outputs a tensor of logits; Softmax converts them to probabilities. The class label and confidence percentage are packaged into a JSON dictionary and returned to the browser for DOM rendering."
            ),
            (
                "How do you handle errors between system components?",
                "Through try-except blocks, standardized HTTP status codes (200 for success, 400 for bad parameters, 500 with descriptive details), and automatic fallback to simulation if hardware is unplugged."
            ),
            (
                "Why did you separate the frontend and backend?",
                "Separation of concerns ensures that heavy deep learning computations and hardware serial drivers do not freeze or block the browser UI, ensuring a smooth 60 FPS user experience."
            ),
            (
                "How are the different modules integrated?",
                "Through unified REST endpoints and singleton service instances (`hal` and `audio_service`) initialized once at application startup in `server.py`."
            ),
            (
                "How does the system handle multiple requests?",
                "FastAPI runs asynchronously on Uvicorn using an ASGI event loop, handling concurrent requests non-blockingly while worker threads manage delayed audio."
            ),
            (
                "What would happen if the backend server became unavailable?",
                "The frontend UI displays a clear connectivity banner ('Backend offline, attempting reconnect') and preserves current device states without erratic switching."
            )
        ]
    },
    {
        "section_id": 13,
        "section_title": "13. Technologies and Programming Languages",
        "qa": [
            (
                "Which programming languages did you use?",
                "Python 3.13 for the backend, machine learning, and HAL layer; JavaScript (ES6+), HTML5, and CSS3 for the responsive clinical frontend interface."
            ),
            (
                "Why did you choose Python?",
                "Python is the undisputed standard for biomedical signal processing and deep learning, providing mature libraries like PyTorch, SciPy, MNE, and NumPy alongside modern web frameworks like FastAPI."
            ),
            (
                "What is FastAPI?",
                "FastAPI is a modern, high-performance web framework for building APIs with Python based on standard Python type hints and Starlette, offering speeds comparable to NodeJS and Go."
            ),
            (
                "Why did you use FastAPI instead of Flask?",
                "FastAPI supports native asynchronous concurrency (`async/await`), automatic OpenAPI documentation, strict request validation, and substantially higher throughput than synchronous Flask."
            ),
            (
                "What is Uvicorn?",
                "Uvicorn is a lightning-fast ASGI (Asynchronous Server Gateway Interface) web server implementation for Python based on `uvloop` and `httptools`."
            ),
            (
                "What is the role of HTML, CSS, and JavaScript in your project?",
                "HTML structures the 8 application views; CSS delivers the professional pastel-green accessible university design; JavaScript manages user events, the Web Speech API, and dynamic DOM rendering."
            ),
            (
                "What is an API?",
                "An Application Programming Interface (API) is a set of rules and protocols that allows different software applications to communicate and exchange data."
            ),
            (
                "What is a REST API?",
                "Representational State Transfer (REST) is an architectural style for networked applications relying on stateless, client-server, cacheable communications using standard HTTP methods."
            ),
            (
                "What is an HTTP POST request?",
                "An HTTP method used to send data to the server to create or execute a resource, used in NeuroHome to submit EEG classification requests and trigger appliance actuations."
            ),
            (
                "What is an HTTP GET request?",
                "An HTTP method used to retrieve data from the server without modifying state, used in NeuroHome to fetch HAL telemetry, mode status, and dataset images."
            ),
            (
                "What is JSON?",
                "JavaScript Object Notation (JSON) is a lightweight, human-readable text-based data format used to transmit structured attribute-value pairs between client and server."
            ),
            (
                "Why do you use JSON to exchange data?",
                "It is language-independent, universally parsed by browsers and Python dictionaries, and carries minimal serialization overhead."
            ),
            (
                "What is the role of NumPy in your project?",
                "NumPy provides high-performance multi-dimensional array operations for handling multichannel EEG matrices and mathematical signal transformations."
            ),
            (
                "What is the role of SciPy?",
                "SciPy's `signal` module designs and applies digital filters (Butterworth bandpass, notch filters, and forward-backward zero-phase `filtfilt`)."
            ),
            (
                "What is the role of Pandas?",
                "Pandas manages dataset metadata, loading tabular event triggers and classification results into DataFrames for fast indexing."
            ),
            (
                "What is the role of scikit-learn?",
                "Scikit-learn provides performance evaluation utilities (confusion matrices, ROC-AUC, F1-scores) and baseline machine learning classifiers."
            ),
            (
                "What is the role of PyTorch?",
                "PyTorch is the deep learning framework used to define tensor computations, neural network layers (Conv1D, Conv2D, TCN, Attention), and execute GPU/CPU inference."
            ),
            (
                "What is the purpose of an audio service?",
                "Our `audio_service.py` synthesizes lossless WAV assets (mic chime, buzzer, retry tone, and TTS voice feedback) and manages non-blocking audio streaming."
            ),
            (
                "How are static files served by your backend?",
                "FastAPI mounts `/audio` and `/dataset` directories via `StaticFiles`, allowing the frontend to stream WAV audio and authentic JPEG stimuli directly."
            ),
            (
                "What is the purpose of the requirements.txt file?",
                "It specifies the exact external Python packages and version numbers required to run the project, ensuring reproducible environment installations."
            )
        ]
    },
    {
        "section_id": 14,
        "section_title": "14. Deployment, GitHub, and Hosting",
        "qa": [
            (
                "What does deployment mean?",
                "Deployment is the process of publishing an application onto a remote web server or cloud infrastructure so it is accessible over the internet via a public URL."
            ),
            (
                "Why did you deploy your project online?",
                "To allow academic reviewers, examiners, and external evaluators to test the interactive multimodal smart home interface live without needing local Python installations."
            ),
            (
                "Which hosting platform did you use?",
                "Render (Render.com) as a cloud web service."
            ),
            (
                "Why did you choose Render?",
                "Render provides native Python 3 support, automatic GitHub CI/CD deployments, free TLS/SSL encryption, custom build commands, and dynamic PORT binding."
            ),
            (
                "How did you deploy your application?",
                "By linking the GitHub repository to a Render Web Service, configuring build commands, and setting the start command to bind Uvicorn to `0.0.0.0:$PORT`."
            ),
            (
                "What is GitHub?",
                "GitHub is a cloud-based hosting service for Git repositories, facilitating version control, issue tracking, and collaborative software development."
            ),
            (
                "What is the purpose of your GitHub repository?",
                "It houses all project source code, model weights, unit tests, documentation, and commit history for academic verification."
            ),
            (
                "What is Git?",
                "Git is a distributed version control system that tracks modifications in source code files over time."
            ),
            (
                "What is the difference between Git and GitHub?",
                "Git is the command-line version control tool installed on the local computer. GitHub is the online cloud hosting platform for Git repositories."
            ),
            (
                "What is a commit?",
                "A commit is an immutable snapshot of changes made to the project repository accompanied by an author timestamp and descriptive commit message."
            ),
            (
                "What is a branch?",
                "A branch is an independent development line that allows developers to write and test new features without altering the stable `main` codebase."
            ),
            (
                "What is the purpose of server.py?",
                "It serves as the local server launcher, setting up system paths, importing the FastAPI app instance, and launching Uvicorn on `http://localhost:8000`."
            ),
            (
                "Why does the server use the environment variable PORT?",
                "Cloud platforms like Render dynamically assign random ports (e.g., port 10000 or 443) via the `$PORT` environment variable rather than hardcoding port 8000."
            ),
            (
                "What is the purpose of the application start command?",
                "It instructs the host server which process to launch upon startup, e.g., `uvicorn imagined_speech.app:app --host 0.0.0.0 --port $PORT`."
            ),
            (
                "How does Render install your project's dependencies?",
                "During the build phase, Render runs the Build Command: `pip install fastapi uvicorn numpy pandas python-multipart httpx pillow`."
            ),
            (
                "Why is requirements.txt important during deployment?",
                "It guarantees that all necessary external libraries are installed in the cloud container, preventing `ModuleNotFoundError` crashes."
            ),
            (
                "What is the difference between running locally and running on a cloud server?",
                "Local execution uses local CPU/GPU hardware and localhost IPs; cloud deployment runs inside a containerized Linux instance accessible globally over HTTPS."
            ),
            (
                "Why might an application work locally but fail after deployment?",
                "Due to hardcoded `127.0.0.1` IPs, missing dependencies in `requirements.txt`, case-sensitive Linux paths, or cloud memory limits."
            ),
            (
                "What is the difference between a frontend error and a backend error?",
                "Frontend errors (e.g., JavaScript syntax errors) occur inside the client's browser engine. Backend errors (e.g., Python exceptions, HTTP 500) occur on the server."
            ),
            (
                "How do you check deployment logs?",
                "Through the Render dashboard's 'Logs' tab, which streams real-time stdout and stderr output from the running Uvicorn process."
            ),
            (
                "What does an HTTP status code of 200 mean?",
                "It represents `200 OK`, indicating that the client's HTTP request was received, understood, and successfully processed by the server."
            ),
            (
                "Why might a deployed application respond slowly?",
                "Due to free-tier cloud instance spinning down during inactivity ('cold start'), network latency, or CPU throttling during neural network inference."
            ),
            (
                "What limitations can a free hosting plan have?",
                "512 MB RAM limits, spin-down after 15 minutes of inactivity, no dedicated GPU acceleration, and shared network bandwidth."
            ),
            (
                "How do you ensure that the deployed application uses the latest code?",
                "By committing and pushing changes to GitHub, which automatically triggers Render's webhook to build and deploy the latest commit."
            ),
            (
                "What happens if a required model or audio file is missing from the deployed project?",
                "Our application uses defensive coding with automatic fallback to synthetic Web Audio tones and mock inference, ensuring the site never crashes."
            )
        ]
    },
    {
        "section_id": 15,
        "section_title": "15. Testing and Debugging",
        "qa": [
            (
                "How did you test your project?",
                "We applied multi-level testing: unit testing of neural pipelines, integration testing of API endpoints with FastAPI TestClient, and end-to-end browser user acceptance testing."
            ),
            (
                "What types of testing did you perform?",
                "Unit testing, integration testing, API contract testing, edge-case validation (uncertain confidence <70%), and user interface usability testing."
            ),
            (
                "What is unit testing?",
                "Testing individual functions, classes, or modules in isolation (e.g., validating that the bandpass filter correctly outputs a 250 Hz signal with zero NaN values)."
            ),
            (
                "What is integration testing?",
                "Verifying that multiple modules communicate seamlessly together (e.g., confirming that a speech POST request updates HAL state and triggers audio playback)."
            ),
            (
                "What is system testing?",
                "Validating the complete, integrated software and hardware application against all original engineering requirements and specifications."
            ),
            (
                "How did you verify communication between the frontend and backend?",
                "Using automated FastAPI `TestClient` scripts and Chrome Developer Tools Network tab, verifying 200 OK status codes and correct JSON schema responses."
            ),
            (
                "How did you test the appliance-control API?",
                "By posting test payloads with high confidence (94% -> `EXECUTED`) and low confidence (34% -> `SUPPRESSED_LOW_CONFIDENCE`), ensuring the safety gate behaves properly."
            ),
            (
                "How did you check whether audio files were loading correctly?",
                "By verifying HTTP 200 responses on `/audio/mic_chime.wav` and `/audio/buzzer.wav` and testing HTML5 `<audio>` element playback events."
            ),
            (
                "How do you debug a feature that works locally but not online?",
                "By inspecting Render server terminal logs, checking for relative path mismatches, verifying browser console errors (F12), and testing with CORS headers."
            ),
            (
                "What is the browser Developer Tools Console used for?",
                "To view JavaScript execution logs, inspect runtime warnings, detect unhandled Promise rejections, and test JavaScript variables in real time."
            ),
            (
                "What is the Network tab used for?",
                "To monitor all outgoing HTTP requests, inspect request/response headers and payloads, observe status codes, and analyze network latency."
            ),
            (
                "What does a failed network request indicate?",
                "A 404 indicates an incorrect URL path, a 500 indicates an unhandled server-side exception, and a CORS error indicates cross-origin security blocking."
            ),
            (
                "How would you identify a missing audio request?",
                "In the Network tab, filter by 'Media' or 'Fetch/XHR' and check if requests to `/audio/*.wav` return 404 Not Found or red error indicators."
            ),
            (
                "How would you debug a JavaScript error?",
                "Open the Chrome Console (F12), click on the error stack trace to navigate to the exact source line in `index.html`, and use `console.log()` or breakpoints."
            ),
            (
                "How do you test the system when an API returns an error?",
                "By providing malformed JSON payloads and verifying that the frontend catches the error gracefully and displays a friendly user notification without freezing."
            ),
            (
                "What test cases did you use for invalid commands?",
                "We tested unknown voice phrases (e.g., 'open the garage'), low confidence values (0.25), missing target keys, and rapid double-clicking."
            ),
            (
                "How do you verify that the emergency feature works correctly?",
                "Triggering 'HELP' must bypass the 5-second delay, immediately produce the 880 Hz buzzer sound, highlight the emergency tile, and log a critical dispatch event."
            ),
            (
                "How would you test the system with a new user?",
                "Conduct a 3-minute visual P300 calibration session, record ERP epochs, compute subject-specific accuracy, and observe real-time appliance switching."
            ),
            (
                "What bugs did you encounter during development?",
                "Key bugs included PyAudio installation errors on Windows Python 3.13, browser Autoplay policy blocking audio feedback, and Unicode console emoji encoding crashes."
            ),
            (
                "How did you resolve the most challenging bug?",
                "The browser Autoplay block was resolved by adding user-gesture unlock handlers, synthetic Web Audio API oscillators as fallback, and pre-rendered WAV asset caches."
            )
        ]
    }
]
