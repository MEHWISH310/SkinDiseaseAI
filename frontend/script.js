function uploadImage() {
    let fileInput = document.getElementById("imageInput");
    let file = fileInput.files[0];

    if (!file) {
        alert("Please select an image!");
        return;
    }

    let formData = new FormData();
    formData.append("file", file);

    document.getElementById("result").innerText = "Predicting...";

    fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.error) {
            document.getElementById("result").innerText = data.error;
        } else {
            document.getElementById("result").innerText =
                "Disease: " + data.disease +
                " | Confidence: " + data.confidence + "%";
        }
    })
    .catch(() => {
        document.getElementById("result").innerText = "Server error!";
    });
}