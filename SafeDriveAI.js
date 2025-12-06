// SafeDriveAI.js - 최종 완성 버전 (실시간 평균 SDLP 업데이트 로직 복구 및 수정)
const API = "http://127.0.0.1:8000";
let jobId = null;
let pollInterval = null;
let webcamStream = null;

// 🔊 경고음 설정 (같은 폴더에 beep.mp3)
const beepSound = new Audio('beep.mp3');

document.addEventListener("DOMContentLoaded", () => {
    // 🎥 웹캠 시작!
    startWebcam();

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
});

// ============================================
// 🔊 경고음 + 음성 멘트 함수
// ============================================
function playAlertWithVoice(type) {
    // 멘트 설정
    let message = "";
    if (type === "warning") {
        message = "음주 운전이 의심됩니다. 주의하세요.";
    } else if (type === "danger") {
        message = "음주 운전 위험! 즉시 안전한 곳에 정차하세요.";
    }
    
    // 1. 경고음 재생
    beepSound.currentTime = 0;
    beepSound.play().catch(err => {
        console.log("경고음 재생 실패:", err);
    });
    
    // 2. 경고음 끝나면 음성 멘트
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
// 🎥 웹캠 관련 함수
// ============================================
async function startWebcam() {
    const video = document.getElementById("webcam");
    const statusText = document.getElementById("driver-status");

    if (!video || !statusText) {
        console.error("❌ 웹캠 요소를 찾을 수 없습니다.");
        return;
    }

    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },
            audio: false
        });

        video.srcObject = webcamStream;
        
        video.onloadedmetadata = () => {
            video.play();
            statusText.innerHTML = "웹캠 연결됨 <span style='color:#28a745'>✅</span>";
            console.log("✅ 웹캠 연결 성공!");
        };

    } catch (err) {
        console.error("❌ 웹캠 연결 실패:", err);
        
        if (err.name === "NotAllowedError") {
            statusText.innerHTML = "웹캠 권한 거부됨 <span style='color:#dc3545'>❌</span>";
        } else if (err.name === "NotFoundError") {
            statusText.innerHTML = "웹캠 없음 <span style='color:#dc3545'>❌</span>";
        } else {
            statusText.innerHTML = "웹캠 오류 <span style='color:#dc3545'>❌</span>";
        }
    }
}

function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
}

// ============================================
// 📤 업로드 관련 함수
// ============================================
function startUpload(file) {
    // UI 전환
    document.getElementById("upload-area").style.display = "none";
    document.getElementById("loading-area").style.display = "flex";
    document.getElementById("result-video").style.display = "none";
    
    // 최종 판정 로딩 상태로 변경 (진행률 없이!)
    updateVerdictLoading(true, "분석 대기 중...");
    
    // 외부 패널 상태 초기화
    updateExternalPanelStatus("processing");
    
    // SDLP 초기화
    document.getElementById("sdlp").textContent = "0.000";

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
                // 백엔드에서 s.sdlp와 s.risk_score를 직접 보낸다고 가정
                console.log("📊 진행률:", s.progress + "%", "SDLP:", s.sdlp, "Risk:", s.risk_score);
                
                // 진행률 표시 (외부 패널에만!)
                document.getElementById("progress-text").textContent = s.progress + "%";

                // ⭐ 실시간 SDLP 업데이트
                if (s.sdlp !== undefined) {
                    document.getElementById("sdlp").textContent = s.sdlp.toFixed(3); // HTML의 <span id="sdlp">에 표시
                }
                
                // ⭐ 실시간 Risk Score 업데이트
                if (s.risk_score !== undefined) {
                    updateRiskDisplay(s.risk_score); // updateRiskDisplay 함수가 HTML의 <span id="risk-status"> 등에 표시
                }
                
                // 완료
                if (s.done && s.result_video_url) {
                    clearInterval(pollInterval);
                    console.log("✅ 처리 완료!");
                    showResult(s);
                }
                
                // 실패
                if (s.status === 'failed') {
                    clearInterval(pollInterval);
                    console.error("❌ 처리 실패:", s.error);
                    alert("처리 실패: " + s.error);
                    location.reload();
                }
            })
            .catch(err => {
                console.error("❌ 상태 조회 실패:", err);
            });
    }, 1000);
}

// ============================================
// 🎨 UI 업데이트 함수들
// ============================================

// Risk 표시 업데이트
function updateRiskDisplay(score) {
    const statusEl = document.getElementById("risk-status");
    const scoreEl = document.getElementById("risk-score");
    
    let statusText = "";
    let statusClass = "";
    
    if (score < 30) {
        statusText = "🟢 정상";
        statusClass = "normal";
    } else if (score < 70) {
        statusText = "🟡 의심";
        statusClass = "warning";
    } else {
        statusText = "🔴 위험";
        statusClass = "danger";
    }
    
    statusEl.textContent = statusText;
    statusEl.className = statusClass;
    scoreEl.textContent = `(${score}점)`;
}

// 외부 패널 상태 업데이트
function updateExternalPanelStatus(status) {
    const panel = document.getElementById("external-panel");
    
    // 기존 상태 클래스 제거
    panel.classList.remove("status-normal", "status-warning", "status-danger", "status-processing");
    
    if (status === "normal") {
        panel.classList.add("status-normal");
    } else if (status === "warning") {
        panel.classList.add("status-warning");
    } else if (status === "danger") {
        panel.classList.add("status-danger");
    } else if (status === "processing") {
         panel.classList.add("status-processing");
    }
}

// 최종 판정 로딩 상태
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

// 최종 판정 결과 표시
function updateFinalVerdict(riskScore, verdictText) {
    const resultBox = document.getElementById("result-box");
    const verdictEl = document.getElementById("verdict");
    
    // 로딩 숨기고 결과 표시
    updateVerdictLoading(false);
    
    // 상태 클래스 제거
    resultBox.classList.remove("status-normal", "status-warning", "status-danger");
    verdictEl.classList.remove("normal", "warning", "danger");
    
    if (riskScore < 30) {
        resultBox.classList.add("status-normal");
        verdictEl.classList.add("normal");
        verdictEl.textContent = "✅ " + verdictText;
    } else if (riskScore < 70) {
        resultBox.classList.add("status-warning");
        verdictEl.classList.add("warning");
        verdictEl.textContent = "⚠️ " + verdictText;
    } else {
        resultBox.classList.add("status-danger");
        verdictEl.classList.add("danger");
        verdictEl.textContent = "🚨 " + verdictText;
    }
}

// ============================================
// 📺 결과 표시
// ============================================
function showResult(status) {
    // 로딩 숨기고 영상 표시
    document.getElementById("loading-area").style.display = "none";
    const video = document.getElementById("result-video");
    
    // 영상 URL 설정
    video.src = API + status.result_video_url + "?t=" + Date.now();
    video.style.display = "block";
    video.play();

    // 최종 SDLP 평균값 표시 (진행 중 표시된 값 유지 또는 최종 값 사용)
    // 백엔드가 최종 결과 시에도 'sdlp' 필드에 최종 평균을 담아 보낸다고 가정
    if (status.sdlp !== undefined) { 
         document.getElementById("sdlp").textContent = status.sdlp.toFixed(3);
    }
    
    // 최종 판정 업데이트 (백엔드에서 verdict 텍스트를 넘겨준다고 가정)
    // updateFinalVerdict(status.risk_score, status.verdict || "분석 완료");

    // 외부 패널 상태 업데이트 + 🔊 경고음/음성!
    if (status.risk_score < 30) {
        updateExternalPanelStatus("normal");
    } else if (status.risk_score < 70) {
        updateExternalPanelStatus("warning");
        playAlertWithVoice("warning");
    } else {
        updateExternalPanelStatus("danger");
        playAlertWithVoice("danger");
    }
    
    // Risk 표시 최종 업데이트 (외부 패널에만!)
    updateRiskDisplay(status.risk_score);

    // 영상 클릭 시 다시 업로드 가능
    video.onclick = () => {
        if (confirm("다시 영상을 업로드하시겠습니까?")) {
            location.reload();
        }
    };
    
    console.log("🎉 외부 분석 완료:", status.verdict, "Risk:", status.risk_score, "Avg SDLP:", status.sdlp);
}