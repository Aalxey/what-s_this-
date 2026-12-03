
document.addEventListener("DOMContentLoaded", () => {
    // --------------------------------------------------
    // ELEMENTS
    // --------------------------------------------------

    const screens = [
        "loading",
        "error",
        "question-screen",
        "reveal-screen",
        "gift-screen",
        "camera-screen",
        "photo-screen"
    ];

    const elements = {};

    screens.forEach(id => {
        elements[id] = document.getElementById(id);
    });

    const questionTitle = document.getElementById("question-title");
    const questionMessage = document.getElementById("question-message");

    const yesButton = document.getElementById("yes-button");
    const noButton = document.getElementById("no-button");

    const receiverName = document.getElementById("receiver-name");
    const giftImage = document.getElementById("gift-image");
    const clothingName = document.getElementById("clothing-name");

    const tryOnButton = document.getElementById("try-on-button");

    const video = document.getElementById("camera-video");
    const canvas = document.getElementById("camera-canvas");
    const ctx = canvas.getContext("2d");

    const cameraLoading = document.getElementById("camera-loading");
    const cameraStatus = document.getElementById("camera-status");

    const captureButton = document.getElementById("capture-button");
    const closeCameraButton = document.getElementById("close-camera-button");

    const capturedPhoto = document.getElementById("captured-photo");
    const savePhotoLink = document.getElementById("save-photo-link");

    const retakeButton = document.getElementById("retake-button");
    const photoCloseButton = document.getElementById("photo-close-button");

    // --------------------------------------------------
    // STATE
    // --------------------------------------------------

    let gift = null;
    let cameraStream = null;
    let poseDetector = null;
    let animationFrame = null;

    let garment = new Image();

    let lastPose = null;
    let lastDetectionTime = 0;
    let detecting = false;

    let cameraActive = false;

    // --------------------------------------------------
    // SCREEN MANAGEMENT
    // --------------------------------------------------

    function showScreen(screenId) {
        screens.forEach(id => {
            elements[id].classList.add("hidden");
        });

        elements[screenId].classList.remove("hidden");
    }

    function showError(message) {
        document.getElementById("error-message").textContent = message;
        showScreen("error");
    }

    // --------------------------------------------------
    // LOAD GIFT
    // --------------------------------------------------

    async function loadGift() {
        try {
            const response = await fetch(
                `/api/gifts/${encodeURIComponent(GIFT_ID)}`
            );

            const data = await response.json();

            if (!response.ok) {
                throw new Error(
                    data.error || "We couldn't find this gift."
                );
            }

            gift = data;

            receiverName.textContent = gift.receiver_name;

            const type = gift.clothing_type.toLowerCase();

            clothingName.textContent =
                type === "hoodie"
                    ? "Your new hoodie"
                    : "Your new sweater";

            questionTitle.textContent =
                `Would you like to wear my ${type}?`;

            giftImage.src = gift.processed_image;
            giftImage.alt = `Your gifted ${type}`;

            garment.onload = () => {
                showScreen("question-screen");
            };

            garment.onerror = () => {
                showError("We couldn't load your gift image.");
            };

            garment.src = gift.processed_image;

        } catch (error) {
            console.error("Gift loading error:", error);
            showError(error.message);
        }
    }

    // --------------------------------------------------
    // YES / NO EXPERIENCE
    // --------------------------------------------------

    function acceptGift() {
        showScreen("reveal-screen");

        setTimeout(() => {
            showScreen("gift-screen");
        }, 1800);
    }

    yesButton.addEventListener("click", acceptGift);

    noButton.addEventListener("click", () => {
        if (noButton.dataset.clicked === "true") {
            return;
        }

        noButton.dataset.clicked = "true";

        questionMessage.textContent =
            "Really? 🥺 Look at these puppy eyes! I picked this just for you.";

        questionTitle.textContent = "Are you sure? 🥺";

        noButton.textContent = "Okay, YES! ❤️";

        noButton.classList.remove("secondary-button");
        noButton.classList.add("primary-button");

        noButton.addEventListener(
            "click",
            acceptGift,
            { once: true }
        );
    });

    // --------------------------------------------------
    // LOAD POSE DETECTION MODEL
    // --------------------------------------------------

    async function loadPoseDetector() {
        if (poseDetector) {
            return;
        }

        if (!window.poseDetection || !window.tf) {
            throw new Error(
                "Body detection library could not load. Check your internet connection."
            );
        }

        await tf.setBackend("webgl");
        await tf.ready();

        poseDetector = await poseDetection.createDetector(
            poseDetection.SupportedModels.MoveNet,
            {
                modelType:
                    poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING
            }
        );
    }

    // --------------------------------------------------
    // OPEN CAMERA
    // --------------------------------------------------

    async function openCamera() {
        try {
            showScreen("camera-screen");

            cameraLoading.classList.remove("hidden");
            cameraLoading.textContent = "Opening your camera...";

            captureButton.disabled = true;

            if (!navigator.mediaDevices ||
                !navigator.mediaDevices.getUserMedia) {
                throw new Error(
                    "Your browser does not support camera access."
                );
            }

            cameraStream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {
                    facingMode: "user",
                    width: { ideal: 1280 },
                    height: { ideal: 720 }
                }
            });

            video.srcObject = cameraStream;

            await new Promise((resolve, reject) => {
                video.onloadedmetadata = resolve;
                video.onerror = reject;
            });

            await video.play();

            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;

            cameraActive = true;
            lastPose = null;

            cameraLoading.textContent =
                "Loading body detection. This may take a moment...";

            await loadPoseDetector();

            if (!cameraActive) {
                return;
            }

            cameraLoading.classList.add("hidden");

            captureButton.disabled = false;

            cameraStatus.textContent =
                "Stand facing the camera. Your clothing will follow your upper body.";

            drawFrame();

        } catch (error) {
            console.error("Camera error:", error);

            stopCamera();

            cameraStatus.textContent =
                "Camera unavailable. Please allow camera permission and try again.";

            cameraLoading.textContent =
                error.message || "We couldn't open the camera.";

            cameraLoading.classList.remove("hidden");
        }
    }

    // --------------------------------------------------
    // FIND BODY LANDMARKS
    // --------------------------------------------------

    function getKeypoint(keypoints, name) {
        return keypoints.find(point => point.name === name);
    }

    // --------------------------------------------------
    // CAMERA FRAME LOOP
    // --------------------------------------------------

    function drawFrame() {
        if (!cameraActive) {
            return;
        }

        const width = canvas.width;
        const height = canvas.height;

        if (video.readyState >= 2) {
            ctx.clearRect(0, 0, width, height);

            // Mirror the front-facing camera.
            ctx.save();

            ctx.translate(width, 0);
            ctx.scale(-1, 1);

            ctx.drawImage(video, 0, 0, width, height);

            ctx.restore();

            // Detect body pose periodically.
            const now = performance.now();

            if (
                poseDetector &&
                !detecting &&
                now - lastDetectionTime > 120
            ) {
                detecting = true;
                lastDetectionTime = now;

                poseDetector.estimatePoses(video)
                    .then(poses => {
                        if (poses.length > 0) {
                            lastPose = poses[0];
                        } else {
                            lastPose = null;
                        }
                    })
                    .catch(error => {
                        console.error(
                            "Pose detection error:",
                            error
                        );
                    })
                    .finally(() => {
                        detecting = false;
                    });
            }

            drawGarment(width, height);
        }

        animationFrame = requestAnimationFrame(drawFrame);
    }

    // --------------------------------------------------
    // DRAW GARMENT OVER BODY
    // --------------------------------------------------

    function drawGarment(width, height) {
        if (!garment.complete || !garment.naturalWidth) {
            return;
        }

        // Default position if body detection is unavailable.
        let centerX = width / 2;
        let topY = height * 0.23;
        let garmentWidth = width * 0.70;

        if (lastPose && lastPose.keypoints) {
            const points = lastPose.keypoints;

            const leftShoulder = getKeypoint(
                points,
                "left_shoulder"
            );

            const rightShoulder = getKeypoint(
                points,
                "right_shoulder"
            );

            if (
                leftShoulder &&
                rightShoulder &&
                leftShoulder.score > 0.2 &&
                rightShoulder.score > 0.2
            ) {
                // Mirror shoulder positions to match selfie video.
                const leftX = width - leftShoulder.x;
                const rightX = width - rightShoulder.x;

                const shoulderDistance =
                    Math.abs(leftX - rightX);

                centerX = (leftX + rightX) / 2;

                garmentWidth = shoulderDistance * 2.35;

                const shoulderY =
                    (leftShoulder.y + rightShoulder.y) / 2;

                topY = shoulderY - garmentWidth * 0.09;

                cameraStatus.textContent =
                    "Body detected! Adjust your position if needed.";
            }
        }

        // Keep the garment's original proportions.
        const ratio =
            garment.naturalHeight / garment.naturalWidth;

        const garmentHeight = garmentWidth * ratio;

        ctx.drawImage(
            garment,
            centerX - garmentWidth / 2,
            topY,
            garmentWidth,
            garmentHeight
        );
    }

    // --------------------------------------------------
    // CAPTURE PHOTO
    // --------------------------------------------------

    function capturePhoto() {
        if (!cameraActive) {
            return;
        }

        const photo = canvas.toDataURL("image/png");

        capturedPhoto.src = photo;
        savePhotoLink.href = photo;

        stopCamera();

        showScreen("photo-screen");
    }

    captureButton.addEventListener(
        "click",
        capturePhoto
    );

    // --------------------------------------------------
    // DOWNLOAD PHOTO WHEN TAPPED
    // --------------------------------------------------

    capturedPhoto.addEventListener("click", () => {
        if (!capturedPhoto.src) {
            return;
        }

        savePhotoLink.click();
    });

    // --------------------------------------------------
    // STOP CAMERA
    // --------------------------------------------------

    function stopCamera() {
        cameraActive = false;

        if (animationFrame) {
            cancelAnimationFrame(animationFrame);
            animationFrame = null;
        }

        if (cameraStream) {
            cameraStream.getTracks().forEach(track => {
                track.stop();
            });

            cameraStream = null;
        }

        video.srcObject = null;
    }

    // --------------------------------------------------
    // BUTTON ACTIONS
    // --------------------------------------------------

    tryOnButton.addEventListener(
        "click",
        openCamera
    );

    closeCameraButton.addEventListener("click", () => {
        stopCamera();
        showScreen("gift-screen");
    });

    retakeButton.addEventListener(
        "click",
        openCamera
    );

    photoCloseButton.addEventListener("click", () => {
        showScreen("gift-screen");
    });

    // --------------------------------------------------
    // START
    // --------------------------------------------------

    loadGift();
});
