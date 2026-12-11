/* Medora PulmoCare interactive screening form, validation sync, and contact form */

(() => {
    "use strict";

    const announcer = document.createElement("div");
    announcer.setAttribute("aria-live", "polite");
    announcer.className = "visually-hidden";
    document.body.append(announcer);

    const announce = (msg) => {
        announcer.textContent = "";
        setTimeout(() => {
            announcer.textContent = msg;
        }, 60);
    };

    const initAccessibleValidation = (form) => {
        if (!form) return;
        const supportsUserInvalid = CSS.supports("selector(:user-invalid)");
        const dirtyMap = new WeakMap();

        const linkError = (el, shown) => {
            const errorId = el.dataset.error;
            if (!errorId) return;
            const ids = (el.getAttribute("aria-describedby") || "")
                .split(/\s+/)
                .filter((id) => id && id !== errorId);
            if (shown) ids.push(errorId);
            if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
            else el.removeAttribute("aria-describedby");
        };

        const syncControl = (el) => {
            if (!el.matches?.("input, select, textarea")) return;
            let invalid = false;
            if (supportsUserInvalid) {
                invalid = el.matches(":user-invalid");
            } else {
                const st = dirtyMap.get(el);
                if (st && st.hasInteracted && st.hasBlurred) {
                    invalid = !el.validity.valid;
                    el.classList.toggle("user-invalid-fallback", invalid);
                    el.classList.toggle("user-valid-fallback", !invalid);
                }
            }
            el.setAttribute("aria-invalid", invalid ? "true" : "false");
            linkError(el, invalid);
        };

        form.querySelectorAll("input, select, textarea").forEach((el) => {
            el.setAttribute("aria-invalid", "false");
        });

        form.addEventListener(
            "blur",
            (e) => {
                const st = dirtyMap.get(e.target) || { hasInteracted: false, hasBlurred: false };
                st.hasBlurred = true;
                dirtyMap.set(e.target, st);
                syncControl(e.target);
            },
            true
        );

        form.addEventListener("input", (e) => {
            const st = dirtyMap.get(e.target) || { hasInteracted: false, hasBlurred: false };
            st.hasInteracted = true;
            dirtyMap.set(e.target, st);
            syncControl(e.target);
        });

        form.addEventListener("change", (e) => {
            const st = dirtyMap.get(e.target) || { hasInteracted: false, hasBlurred: true };
            st.hasInteracted = true;
            st.hasBlurred = true;
            dirtyMap.set(e.target, st);
            syncControl(e.target);
        });

        form.addEventListener(
            "invalid",
            (e) => {
                dirtyMap.set(e.target, { hasInteracted: true, hasBlurred: true });
                syncControl(e.target);
            },
            true
        );
    };

    const escapeHtml = (str) =>
        String(str ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");

    const form = document.getElementById("prediction-workbench-form");
    if (form) {
        initAccessibleValidation(form);

        const sampleSelect = document.getElementById("sample_id");
        const fileInput = document.getElementById("cxr_file");
        const ageInput = document.getElementById("age");
        const sexSelect = document.getElementById("sex");
        const smokeSelect = document.getElementById("smoke");
        const packInput = document.getElementById("smoke_packyears");
        const submitBtn = document.getElementById("predict-submit-btn");
        const errorBox = document.getElementById("workbench-error");
        const resultsCard = document.getElementById("prediction-results-card");
        const quickSampleBtns = document.querySelectorAll("[data-sample-json]");

        const applySampleRow = (sample) => {
            if (!sample) return;
            if (sampleSelect) sampleSelect.value = sample.id || "";
            if (ageInput) ageInput.value = sample.age != null ? sample.age : "";
            if (sexSelect) sexSelect.value = sample.sex || "Unknown";
            if (smokeSelect) smokeSelect.value = sample.smoke || "Unknown";
            if (packInput) {
                packInput.value = sample.smoke_packyears != null ? sample.smoke_packyears : "";
            }
            if (fileInput) fileInput.value = "";
        };

        if (sampleSelect) {
            sampleSelect.addEventListener("change", () => {
                const opt = sampleSelect.selectedOptions[0];
                if (opt && opt.dataset.sample) {
                    applySampleRow(JSON.parse(opt.dataset.sample));
                }
            });
        }

        quickSampleBtns.forEach((btn) => {
            btn.addEventListener("click", () => {
                const sample = JSON.parse(btn.dataset.sampleJson);
                applySampleRow(sample);
                form.requestSubmit();
            });
        });

        const renderResults = (data) => {
            if (!resultsCard) return;
            resultsCard.hidden = false;

            const isPositive = Boolean(data.is_positive);
            const badgeClass = isPositive ? "badge-covid" : "badge-normal";
            const barColor = isPositive ? "#DC2626" : "#059669";

            resultsCard.innerHTML = `
                <div class="card border-0 shadow-sm mt-4">
                    <div class="card-body p-4">
                        <div class="d-flex flex-wrap align-items-center justify-content-between gap-2 pb-3 border-bottom">
                            <div>
                                <span class="text-uppercase small fw-bold text-primary">Screening Assessment</span>
                                <h3 class="h4 mb-0 mt-1">
                                    ${escapeHtml(data.status_title)}
                                    <span class="badge ${badgeClass} ms-2">${escapeHtml(data.predicted_label)}</span>
                                </h3>
                                <p class="small text-muted mb-0 mt-1">${escapeHtml(data.source_label)} &bull; Signal Level: <strong>${escapeHtml(data.risk_level)}</strong></p>
                            </div>
                            <div class="text-md-end">
                                <div class="display-6 fw-bold text-dark mb-0">${data.confidence_pct}%</div>
                                <div class="small text-muted">Assessment Confidence</div>
                            </div>
                        </div>

                        <div class="row g-4 mt-2 align-items-center">
                            <div class="col-md-6">
                                <div class="row g-3">
                                    <div class="col-6">
                                        <div class="cxr-frame">
                                            <img src="${data.preview_image}" alt="Uploaded chest X-ray radiograph">
                                            <p class="small text-light mb-0 mt-2">Chest Radiograph</p>
                                        </div>
                                    </div>
                                    <div class="col-6">
                                        <div class="cxr-frame">
                                            <img src="${data.gradcam_image}" alt="Highlighted pulmonary attention regions on chest X-ray">
                                            <p class="small text-light mb-0 mt-2">AI Attention Map</p>
                                        </div>
                                    </div>
                                </div>
                            </div>
                            <div class="col-md-6">
                                <h4 class="h6 text-uppercase text-muted fw-bold mb-3">Modality Breakdown</h4>

                                <div class="mb-3">
                                    <div class="d-flex justify-content-between small fw-semibold mb-1">
                                        <span>Combined Screening Score</span>
                                        <span>${data.covid_probability_pct}%</span>
                                    </div>
                                    <div class="prob-bar-track">
                                        <div class="prob-bar-fill" style="width:${data.covid_probability_pct}%; background:${barColor};"></div>
                                    </div>
                                </div>

                                <div class="mb-3">
                                    <div class="d-flex justify-content-between small fw-semibold mb-1">
                                        <span>Radiographic Imaging Signal</span>
                                        <span>${data.imaging_score_pct}%</span>
                                    </div>
                                    <div class="prob-bar-track">
                                        <div class="prob-bar-fill bg-primary" style="width:${data.imaging_score_pct}%;"></div>
                                    </div>
                                </div>

                                <div class="mb-3">
                                    <div class="d-flex justify-content-between small fw-semibold mb-1">
                                        <span>Clinical Profile Signal</span>
                                        <span>${data.clinical_score_pct}%</span>
                                    </div>
                                    <div class="prob-bar-track">
                                        <div class="prob-bar-fill bg-secondary" style="width:${data.clinical_score_pct}%;"></div>
                                    </div>
                                </div>

                                <div class="p-3 rounded bg-light border small text-dark">
                                    <strong>Clinical Guidance:</strong> ${escapeHtml(data.recommendation)}
                                </div>
                            </div>
                        </div>

                        <p class="small text-muted mt-3 mb-0">
                            <i class="fa-solid fa-circle-info me-1 text-primary" aria-hidden="true"></i>
                            For clinical decision support only. Always confirm findings with a licensed physician and standard laboratory testing.
                        </p>
                    </div>
                </div>
            `;
            resultsCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
        };

        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            if (!form.checkValidity()) {
                const firstInvalid = form.querySelector(":invalid");
                if (firstInvalid) firstInvalid.focus();
                return;
            }

            if (errorBox) {
                errorBox.hidden = true;
                errorBox.textContent = "";
            }

            const origHtml = submitBtn.innerHTML;
            submitBtn.disabled = true;
            submitBtn.innerHTML =
                '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Analyzing Radiograph...';

            try {
                const formData = new FormData(form);
                const resp = await fetch("/api/predict", { method: "POST", body: formData });
                const payload = await resp.json();
                if (!resp.ok) {
                    throw new Error(payload.error || "Unable to analyze the image.");
                }
                renderResults(payload);
                announce(
                    `Screening complete: ${payload.status_title}, confidence ${payload.confidence_pct} percent.`
                );
            } catch (err) {
                if (errorBox) {
                    errorBox.textContent = err.message;
                    errorBox.hidden = false;
                }
                announce(`Error: ${err.message}`);
            } finally {
                submitBtn.disabled = false;
                submitBtn.innerHTML = origHtml;
            }
        });
    }

    const contactForm = document.getElementById("contact-form");
    if (contactForm) {
        initAccessibleValidation(contactForm);
        const contactStatus = document.getElementById("contact-status");
        contactForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            if (!contactForm.checkValidity()) {
                const firstInvalid = contactForm.querySelector(":invalid");
                if (firstInvalid) firstInvalid.focus();
                return;
            }
            const resp = await fetch("/api/contact", {
                method: "POST",
                body: new FormData(contactForm),
            });
            const data = await resp.json();
            if (contactStatus) {
                contactStatus.textContent = data.message || "Message received.";
                contactStatus.hidden = false;
            }
            contactForm.reset();
            announce(data.message || "Message sent.");
        });
    }
})();
