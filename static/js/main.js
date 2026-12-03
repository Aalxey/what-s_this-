
const modal = document.getElementById("giftModal");

const createGiftButton = document.getElementById("createGift");
const closeModalButton = document.getElementById("closeModal");

const giftForm = document.getElementById("giftForm");
const receiverNameInput = document.getElementById("receiverName");
const clothingTypeInput = document.getElementById("clothingType");

const formSection = document.getElementById("formSection");
const cameraSection = document.getElementById("cameraSection");
const previewSection = document.getElementById("previewSection");
const resultsSection = document.getElementById("resultsSection");

const camera = document.getElementById("camera");
const cameraStatus = document.getElementById("cameraStatus");

const hoodieGuide = document.getElementById("hoodieGuide");
const sweaterGuide = document.getElementById("sweaterGuide");

const captureCanvas = document.getElementById("captureCanvas");
const capturedImage = document.getElementById("capturedImage");
const processedImage = document.getElementById("processedImage");

const captureButton = document.getElementById("captureButton");
const retakeButton = document.getElementById("retakeButton");
const analyzeButton = document.getElementById("analyzeButton");
const finishButton = document.getElementById("finishButton");

const statusMessage = document.getElementById("statusMessage");
const measurementResults = document.getElementById("measurementResults");
const measurementNote = document.getElementById("measurementNote");
const giftIdDisplay = document.getElementById("giftId");

let cameraStream = null;
let capturedBlob = null;
let previewURL = null;

let receiverName = "";
let clothingType = "";


function showSection(section) {
    [
        formSection,
        cameraSection,
        previewSection,
        resultsSection
    ].forEach(item => item.classList.add("hidden"));

    section.classList.remove("hidden");
}


function updateGuide() {
    hoodieGuide.classList.add("hidden");
    sweaterGuide.classList.add("hidden");

    if (clothingType === "hoodie") {
        hoodieGuide.classList.remove("hidden");
    }

    if (clothingType === "sweater") {
        sweaterGuide.classList.remove("hidden");
    }
}


function stopCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    camera.srcObject = null;
}


async function startCamera() {
    stopCamera();

    if (!navigator.mediaDevices?.getUserMedia) {
        cameraStatus.textContent =
            "Camera unavailable. Use localhost or HTTPS.";
        return;
    }

    try {
        cameraStatus.textContent = "Starting camera...";

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: { ideal: "environment" },
                width: { ideal: 1600 },
                height: { ideal: 1200 }
            },
            audio: false
        });

        camera.srcObject = cameraStream;
        await camera.play();

        cameraStatus.textContent =
            "Show the full garment and calibration marker.";

    } catch (error) {
        console.error(error);
        cameraStatus.textContent =
            "Camera permission denied or camera unavailable.";
    }
}


function resetInterface() {
    stopCamera();

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

    giftForm.reset();

    capturedBlob = null;
    receiverName = "";
    clothingType = "";

    capturedImage.removeAttribute("src");
    processedImage.removeAttribute("src");

    statusMessage.textContent = "";
    measurementResults.innerHTML = "";
    measurementNote.textContent = "";

    updateGuide();
    showSection(formSection);
}


createGiftButton.addEventListener("click", () => {
    modal.classList.remove("hidden");
    resetInterface();
});


closeModalButton.addEventListener("click", () => {
    modal.classList.add("hidden");
    resetInterface();
});


modal.addEventListener("click", event => {
    if (event.target === modal) {
        modal.classList.add("hidden");
        resetInterface();
    }
});


giftForm.addEventListener("submit", async event => {
    event.preventDefault();

    receiverName = receiverNameInput.value.trim();
    clothingType = clothingTypeInput.value;

    if (!receiverName || !["hoodie", "sweater"].includes(clothingType)) {
        alert("Please enter a name and choose your clothing.");
        return;
    }

    updateGuide();
    showSection(cameraSection);

    await startCamera();
});


function capturePhoto() {
    if (!cameraStream || !camera.videoWidth || !camera.videoHeight) {
        cameraStatus.textContent = "Camera is not ready.";
        return;
    }

    const sourceWidth = camera.videoWidth;
    const sourceHeight = camera.videoHeight;

    // Match the camera container's 4:3 object-fit: cover crop.
    const targetRatio = 4 / 3;
    const sourceRatio = sourceWidth / sourceHeight;

    let sx = 0;
    let sy = 0;
    let sw = sourceWidth;
    let sh = sourceHeight;

    if (sourceRatio > targetRatio) {
        sw = sourceHeight * targetRatio;
        sx = (sourceWidth - sw) / 2;
    } else if (sourceRatio < targetRatio) {
        sh = sourceWidth / targetRatio;
        sy = (sourceHeight - sh) / 2;
    }

    captureCanvas.width = 1200;
    captureCanvas.height = 900;

    const context = captureCanvas.getContext("2d");

    context.drawImage(
        camera,
        sx, sy, sw, sh,
        0, 0, 1200, 900
    );

    captureCanvas.toBlob(blob => {
        if (!blob) {
            alert("Could not capture the photo.");
            return;
        }

        capturedBlob = blob;

        if (previewURL) {
            URL.revokeObjectURL(previewURL);
        }

        previewURL = URL.createObjectURL(blob);
        capturedImage.src = previewURL;

        stopCamera();
        showSection(previewSection);

    }, "image/jpeg", 0.94);
}


captureButton.addEventListener("click", capturePhoto);


retakeButton.addEventListener("click", async () => {
    capturedBlob = null;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

    capturedImage.removeAttribute("src");

    showSection(cameraSection);
    await startCamera();
});


function displayMeasurements(measurements) {
    const labels = {
        shoulder_width_cm: "Shoulder width",
        chest_width_cm: "Chest width",
        body_length_cm: "Body length",
        sleeve_length_cm: "Sleeve length",
        sleeve_width_cm: "Sleeve width",
        overall_width_cm: "Overall garment width",
        overall_height_cm: "Overall garment height"
    };

    measurementResults.innerHTML = "";

    Object.entries(labels).forEach(([key, label]) => {
        const value = measurements[key];

        if (value === undefined) return;

        const card = document.createElement("div");
        card.className = "measurement-card";

        const name = document.createElement("span");
        name.textContent = label;

        const result = document.createElement("strong");
        result.textContent = `${value} cm`;

        card.append(name, result);
        measurementResults.appendChild(card);
    });

    measurementNote.textContent =
        measurements.measurement_note || "";
}


analyzeButton.addEventListener("click", async () => {
    if (!capturedBlob) {
        statusMessage.textContent = "Capture a photo first.";
        return;
    }

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyzing...";
    statusMessage.textContent =
        "Detecting the calibration marker and garment...";

    const formData = new FormData();

    formData.append("receiver_name", receiverName);
    formData.append("clothing_type", clothingType);
    formData.append("image", capturedBlob, "garment.jpg");

    try {
        const response = await fetch("/api/gifts", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Garment analysis failed.");
        }

        displayMeasurements(result.measurements);

        processedImage.src = result.processed_image;
        giftIdDisplay.textContent = result.gift_id;

        showSection(resultsSection);

    } catch (error) {
        console.error(error);
        statusMessage.textContent = error.message;

    } finally {
        analyzeButton.disabled = false;
        analyzeButton.textContent = "Analyze Garment";
    }
});


finishButton.addEventListener("click", () => {
    modal.classList.add("hidden");
    resetInterface();
});
