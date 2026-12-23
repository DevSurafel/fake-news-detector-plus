console.log('loaded...');
const FAKE_NEWS_URL = "http://127.0.0.1:8000/api/predict-fakeness";
const MIN_SELECTION_LENGTH = 10;

let spanSelection = null;

async function detectFakeNews(text) {
    const data = {
        text: text
    }
    return fetch(FAKE_NEWS_URL, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify(data),
    });
}

document.addEventListener("mouseup", (event) => {
    if (spanSelection) {
        // Reset and remove span selection
        document.body.removeChild(spanSelection);
        spanSelection = null;
    }
    let text = ""
    if (window.getSelection) {
        text = window.getSelection().toString();
    } else if (document.selection && document.selection.type != "Control") {
        text = document.selection.createRange().text;
    }
    text = text.trim();
    // Ignore accidental clicks and single-word selections
    if (text.length < MIN_SELECTION_LENGTH) return;
    detectFakeNews(text)
        .then(res => {
            if (!res.ok) throw new Error(`API returned ${res.status}`);
            return res.json();
        })
        .then(data => {
            const imgURL = chrome.runtime.getURL("images/trump_amca_48.png");
            const spanElem = document.createElement("span");
            
            spanElem.className = "popup-tag";
            spanElem.style.display = "flex";
            spanElem.style.left = `${window.scrollX + event.clientX}px`;
            spanElem.style.top = `${window.scrollY + event.clientY}px`;
            let label;
            if (!data.label) {
                label = "FAKE!";
                spanElem.style.backgroundColor = "red";
            } else {
                label = "REAL!";
                spanElem.style.backgroundColor = "#4be371";
            }
            // Build the popup with DOM APIs instead of innerHTML
            const img = document.createElement("img");
            img.className = "img-sty";
            img.src = imgURL;
            img.height = 32;
            img.width = 32;
            spanElem.appendChild(img);
            const confidence = typeof data.confidence === "number"
                ? ` (${Math.round(data.confidence * 100)}%)` : "";
            spanElem.appendChild(document.createTextNode(`${label}${confidence}`));
            document.body.appendChild(spanElem);
            spanSelection = spanElem;

        })
        .catch((error) => {
            console.error("Error:", error);
        });

});
