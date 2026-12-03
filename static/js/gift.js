
document.addEventListener("DOMContentLoaded", async () => {

    const loading = document.getElementById("loading");
    const error = document.getElementById("error");
    const errorMessage = document.getElementById("error-message");
    const giftContent = document.getElementById("gift-content");

    const receiverName = document.getElementById("receiver-name");
    const giftImage = document.getElementById("gift-image");
    const clothingName = document.getElementById("clothing-name");

    const tryOnButton = document.getElementById("try-on-button");

    try {

        const response = await fetch(`/api/gifts/${GIFT_ID}`);

        const gift = await response.json();

        if (!response.ok) {
            throw new Error(gift.error || "This gift could not be found.");
        }

        receiverName.textContent = gift.receiver_name;

        clothingName.textContent =
            gift.clothing_type === "hoodie"
                ? "Your new hoodie"
                : "Your new sweater";

        giftImage.src = gift.processed_image;

        giftImage.alt = `Gifted ${gift.clothing_type}`;

        giftImage.onerror = () => {
            showError("We couldn't load the gift image.");
        };

        giftImage.onload = () => {
            loading.classList.add("hidden");
            giftContent.classList.remove("hidden");
        };

        tryOnButton.addEventListener("click", () => {
            alert("The virtual try-on experience is coming next!");
        });

    } catch (err) {

        showError(err.message);

    }

    function showError(message) {

        loading.classList.add("hidden");
        giftContent.classList.add("hidden");

        errorMessage.textContent = message;
        error.classList.remove("hidden");

    }

});
