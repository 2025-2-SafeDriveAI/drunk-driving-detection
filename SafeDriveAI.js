// SafeDriveAI.js - 내부 + 외부 종합 판정 버전
const API = "http://127.0.0.1:8000";
let jobId = null;
let pollInterval = null;

// 🔊 경고음 설정
const beepSound = new Audio('beep.mp3');

// ============================================
// 🎯 내부 상태 추적 (영상 처리 중 최악의 상태 기록)
// ============================================
let isProcessing = false;           // 외부 영상 처리 중인지
let insideWorstLevel = "NORMAL";    // 처리 중 최악의 내부 상태
let insideSuspectCount = 0;         // SUSPECT 횟수
let insideDangerCount = 0;          // DANGER 횟수

function resetInsideTracking() {
    insideWorstLevel = "NORMAL";
    insideSuspectCount = 0;
    insideDangerCount = 0;
}

function updateInsideWorst(level) {
    if (!isProcessing) return;
    
    if (level === "SUSPECT") {
        insideSuspectCount++;
        if (insideWorstLevel === "NORMAL") {
            insideWorstLevel = "SUSPECT";
        }
    } else if (level === "DANGER") {
        insideDangerCount++;
        insideWorstLevel = "DANGER";  // 한 번이라도 DANGER면 DANGER
    }
}

// ============================================
// 🎯 최종 판정 계산 (내부 + 외부 종합)
// ============================================
function calculateFinalVerdict(externalRiskScore) {
    // 외부 상태 결정 (점수 기반)
    let externalLevel = "NORMAL";
    if (externalRiskScore >= 70) {
        externalLevel = "DANGER";
    } else if (externalRiskScore >= 30) {
        externalLevel = "SUSPECT";
    }
    
    // 레벨을 숫자로 변환 (비교용)
    const levels = { "NORMAL": 0, "SUSPECT": 1, "DANGER": 2 };
    const insideScore = levels[insideWorstLevel];
    const externalScore = levels[externalLevel];
    
    // 🎯 둘 중 더 나쁜 것 선택
    const finalScore = Math.max(insideScore, externalScore);
    
    let finalLevel, finalText, finalClass;
    
    if (finalScore === 2) {
        finalLevel = "DANGER";
        finalText = "🚨 음주 운전 위험";
        finalClass = "danger";
    } else if (finalScore === 1) {
        finalLevel = "SUSPECT";
        finalText = "⚠️ 음주 운전 의심";
        finalClass = "warning";
    } else {
        finalLevel = "NORMAL";
        finalText = "✅ 정상 주행";
        finalClass = "normal";
    }
    
    return { 
        level: finalLevel, 
        text: finalText, 
        class: finalClass,
        insideLevel: insideWorstLevel,
        externalLevel: externalLevel
    };
}

document.addEventListener("DOMContentLoaded", () => {
    // 내부 카메라 상태 폴링 시작
    startInsideStatusPolling();

    // 업로드 영역 클릭 시 파일 선택
    document.getElementById("upload-area").addEventListener("click", () => {
        document.getElementById("video-input").click();
    });

    // 파일 선택 시 업로드 시작
    document.getElementById("video-input").addEventListener("change", (e) => {
        const file = e.target.files[0];
        if (!file) return;
        startUpload(file);
    });

    // 'C' 키로 내부 카메라 영점 재조절
    document.addEventListener("keydown", (e) => {
        if (e.key === "c" || e.key === "C") {
            fetch(`${API}/api/inside/recalibrate`, { method: "POST" })
                .then(r => {
                    if (!r.ok) throw new Error("recalibrate 실패");
                    console.log("✅ 내부 카메라 영점 재조절 완료");
                })
                .catch(err => console.error("❌ 영점 재조절 실패:", err));
        }
    });
});

// ============================================
// 🔊 경고음 + 음성 멘트
// ============================================
function playAlertWithVoice(type) {
    let message = "";
    if (type === "warning" || type === "SUSPECT") {
        message = "음주 운전이 의심됩니다. 주의하세요.";
    } else if (type === "danger" || type === "DANGER") {
        message = "음주 운전 위험! 즉시 안전한 곳에 정차하세요.";
    }
    
    beepSound.currentTime = 0;
    beepSound.play().catch(err => console.log("경고음 재생 실패:", err));
    
    beepSound.onended = () => {
        const utterance = new SpeechSynthesisUtterance(message);
        utterance.lang = 'ko-KR';
        utterance.rate = 1.2;
        utterance.pitch = 1.3;
        utterance.volume = 1;
        window.speechSynthesis.speak(utterance);
    };
}

// ============================================
// 🎥 내부 카메라 상태 폴링
// ============================================
function startInsideStatusPolling() {
    setInterval(() => {
        fetch(`${API}/api/inside/status`)
            .then(r => {
                if (!r.ok) throw new Error("내부 상태 조회 실패");
                return r.json();
            })
            .then(status => {
                updateInsideUI(status);
                // 🎯 영상 처리 중이면 최악 상태 추적
                updateInsideWorst(status.risk_level);
            })
            .catch(err => {
                console.log("내부 상태 대기 중...");
            });
    }, 500);
}

function updateInsideUI(status) {
    // ⬇️⬇️⬇️ 디버깅 출력 추가 ⬇️⬇️⬇️
    console.log("--- Received Status ---");
    console.log("Risk Level:", status.risk_level);
    console.log("Flushing Features:", status.flushing_features);
    
    if (status.flushing_features) {
        console.log("  AMP:", status.flushing_features.amp);
        console.log("  R:", status.flushing_features.mean_r);
    } else {
        console.log("Flushing Features is NOT present in status.");
    }
    // ⬆️⬆️⬆️ 디버깅 출력 추가 ⬆️⬆️⬆️s


    const pitchEl = document.getElementById("pitch");
    const eyeEl = document.getElementById("eye_sec");
    
    // 홍조 수치 업데이트 로직 수정 시작
    const ampEl = document.getElementById("flushing_amp"); 
    const meanREl = document.getElementById("flushing_mean_r");
    
    const riskEl = document.getElementById("risk_text");
    const panel = document.getElementById("internal-panel");

    // 숫자 값 업데이트
    if (pitchEl && status.pitch !== undefined) {
        pitchEl.textContent = status.pitch.toFixed(1);
    }
    if (eyeEl && status.eye_closed_sec !== undefined) {
        eyeEl.textContent = status.eye_closed_sec.toFixed(1);
    }
    
    // status.flushing_features 객체가 존재한다고 가정하고 값을 업데이트합니다.
    if (status.flushing_features) {
        if (ampEl && status.flushing_features.amp !== undefined) {
            ampEl.textContent = status.flushing_features.amp.toFixed(4);
        }
        if (meanREl && status.flushing_features.mean_r !== undefined) {
            meanREl.textContent = status.flushing_features.mean_r.toFixed(1);
        }
    } else {
        // 데이터가 없을 경우 초기화 (HTML의 '-'를 유지하거나, 명시적으로 '-'로 설정)
        if (ampEl) ampEl.textContent = "-";
        if (meanREl) meanREl.textContent = "-";
    }

    // 위험도 UI 업데이트
    if (!riskEl) return;

    riskEl.className = "status-badge";
    panel.classList.remove("status-normal", "status-warning", "status-danger");

    if (status.risk_level === "NORMAL") {
        riskEl.textContent = "✅ 정상";
        riskEl.classList.add("normal");
        panel.classList.add("status-normal");
    } else if (status.risk_level === "SUSPECT") {
        riskEl.textContent = "⚠️ 주의";
        riskEl.classList.add("suspect");
        panel.classList.add("status-warning");
    } else if (status.risk_level === "DANGER") {
        riskEl.textContent = "🚨 위험";
        riskEl.classList.add("danger");
        panel.classList.add("status-danger");
    } else {
        riskEl.textContent = "⚪ 확인 중";
        riskEl.classList.add("normal");
    }
}

// ============================================
// 📤 외부 카메라 업로드
// ============================================
function startUpload(file) {
    // 🎯 내부 상태 추적 시작
    isProcessing = true;
    resetInsideTracking();
    
    document.getElementById("upload-area").style.display = "none";
    document.getElementById("loading-area").style.display = "flex";
    document.getElementById("result-video").style.display = "none";
    
    updateVerdictLoading(true, "내부·외부 동시 분석 중...");
    updateExternalPanelStatus("processing");
    
    // 외부 상태 배지 업데이트
    const extStatus = document.getElementById("external-status");
    if (extStatus) {
        extStatus.textContent = "⏳ 분석 중";
        extStatus.className = "status-badge";
    }

    const form = new FormData();
    form.append("video", file);

    fetch(`${API}/api/external/upload`, { 
        method: "POST", 
        body: form 
    })
    .then(r => {
        if (!r.ok) throw new Error("업로드 실패");
        return r.json();
    })
    .then(data => {
        jobId = data.job_id;
        console.log("✅ 업로드 완료! Job ID:", jobId);
        pollStatus();
    })
    .catch(err => {
        console.error("❌ 업로드 실패:", err);
        alert("업로드 실패: " + err.message);
        isProcessing = false;
        location.reload();
    });
}

function pollStatus() {
    if (pollInterval) clearInterval(pollInterval);
    
    pollInterval = setInterval(() => {
        fetch(`${API}/api/external/status/${jobId}`)
            .then(r => {
                if (!r.ok) throw new Error("상태 조회 실패");
                return r.json();
            })
            .then(s => {
                console.log("📊 진행률:", s.progress + "%", "SDLP:", s.sdlp);
                console.log("📊 내부 추적 - 최악:", insideWorstLevel, 
                            "SUSPECT:", insideSuspectCount, "DANGER:", insideDangerCount);
                
                document.getElementById("progress-text").textContent = s.progress + "%";

                if (s.sdlp !== undefined) {
                    document.getElementById("sdlp").textContent = s.sdlp.toFixed(3);
                }
                
                if (s.risk_score !== undefined) {
                    updateRiskDisplay(s.risk_score);
                }

                if (s.done && s.result_video_url) {
                    clearInterval(pollInterval);
                    isProcessing = false;  // 🎯 추적 종료
                    console.log("✅ 처리 완료!");
                    console.log("📊 최종 내부 상태:", insideWorstLevel);
                    showResult(s);
                }
                
                if (s.status === 'failed') {
                    clearInterval(pollInterval);
                    isProcessing = false;
                    console.error("❌ 처리 실패:", s.error);
                    alert("처리 실패: " + s.error);
                    location.reload();
                }
            })
            .catch(err => console.error("❌ 상태 조회 실패:", err));
    }, 1000);
}

// ============================================
// 🎨 UI 업데이트 함수들
// ============================================
function updateRiskDisplay(score) {
    const extStatus = document.getElementById("external-status");
    
    let statusText = "";
    let statusClass = "";
    
    if (score < 30) {
        statusText = "✅ 정상";
        statusClass = "normal";
    } else if (score < 70) {
        statusText = "⚠️ 의심";
        statusClass = "warning";
    } else {
        statusText = "🚨 위험";
        statusClass = "danger";
    }
    
    if (extStatus) {
        extStatus.textContent = `${statusText} (${score}점)`;
        extStatus.className = "status-badge " + statusClass;
    }
}

function updateExternalPanelStatus(status) {
    const panel = document.getElementById("external-panel");
    panel.classList.remove("status-normal", "status-warning", "status-danger");
    
    if (status === "normal") {
        panel.classList.add("status-normal");
    } else if (status === "warning") {
        panel.classList.add("status-warning");
    } else if (status === "danger") {
        panel.classList.add("status-danger");
    }
}

function updateVerdictLoading(isLoading, text = "분석 대기 중...") {
    const loadingEl = document.getElementById("verdict-loading");
    const verdictEl = document.getElementById("verdict");
    
    if (isLoading) {
        loadingEl.style.display = "flex";
        loadingEl.querySelector("span").textContent = text;
        verdictEl.style.display = "none";
    } else {
        loadingEl.style.display = "none";
        verdictEl.style.display = "block";
    }
}

// ============================================
// 📺 결과 표시 (최종 판정 포함)
// ============================================
function showResult(status) {
    document.getElementById("loading-area").style.display = "none";
    const video = document.getElementById("result-video");
    
    video.src = API + status.result_video_url + "?t=" + Date.now();
    video.style.display = "block";
    video.play();

    // 외부 패널 상태
    if (status.risk_score < 30) {
        updateExternalPanelStatus("normal");
    } else if (status.risk_score < 70) {
        updateExternalPanelStatus("warning");
    } else {
        updateExternalPanelStatus("danger");
    }
    
    updateRiskDisplay(status.risk_score);
    
    // 🎯 최종 판정 계산 (내부 + 외부 종합)
    const finalResult = calculateFinalVerdict(status.risk_score);
    
    console.log("🎯 최종 판정:", finalResult.text);
    console.log("   - 내부 최악:", finalResult.insideLevel, 
                "(SUSPECT:", insideSuspectCount, "회, DANGER:", insideDangerCount, "회)");
    console.log("   - 외부 레벨:", finalResult.externalLevel, "(점수:", status.risk_score, ")");
    
    // 최종 판정 UI 업데이트
    updateFinalVerdict(finalResult);
    
    // 🔊 경고음 (최종 판정 기준)
    if (finalResult.level !== "NORMAL") {
        playAlertWithVoice(finalResult.level);
    }

    // 영상 클릭 시 다시 업로드
    video.onclick = () => {
        if (confirm("다시 영상을 업로드하시겠습니까?")) {
            location.reload();
        }
    };
}

function updateFinalVerdict(result) {
    const resultBox = document.getElementById("result-box");
    const verdictEl = document.getElementById("verdict");
    
    updateVerdictLoading(false);
    
    resultBox.classList.remove("status-normal", "status-warning", "status-danger");
    verdictEl.classList.remove("normal", "warning", "danger");
    
    resultBox.classList.add("status-" + result.class);
    verdictEl.classList.add(result.class);
    verdictEl.textContent = result.text;
}