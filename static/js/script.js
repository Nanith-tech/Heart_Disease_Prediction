document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("assessment-form");
    const btn = document.getElementById("predict-btn");

    document.querySelectorAll("input[type='range']").forEach((slider) => {
        const outputId = slider.dataset.output;
        const output = document.getElementById(outputId);
        if (!output) return;

        const updateValue = () => {
            output.textContent = slider.value;
        };

        slider.addEventListener("input", updateValue);
        updateValue();
    });

    if (form && btn) {
        form.addEventListener("submit", () => {
            btn.classList.add("loading");
            btn.disabled = true;
            const text = btn.querySelector(".btn-text");
            if (text) text.textContent = "Analyzing...";
        });
    }
});
