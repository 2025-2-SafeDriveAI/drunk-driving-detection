// SafeDriveAI.js - 백엔드 API 연동 (최종 버전)
const API = "http://127.0.0.1:8000";
let jobId = null;
let pollInterval = null;

document.addEventListener("DOMContentLoaded", () => {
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

  startInsideStatusPolling();

  document.addEventListener("keydown", (e) => {
    if (e.key === "c" || e.key === "C") {
      fetch(`${API}/api/inside/recalibrate`, {
        method: "POST",
      })
        .then((r) => {
          if (!r.ok) throw new Error("recalibrate 실패");
          console.log("✅ 내부 카메라 영점 재조절 요청 완료");
        })
        .catch((err) => {
          console.error("❌ 영점 재조절 요청 실패:", err);
        });
    }
  });
});

function startUpload(file) {
  // UI 전환: 업로드 영역 숨기고 로딩 표시
  document.getElementById("upload-area").style.display = "none";
  document.getElementById("loading-area").style.display = "flex";
  document.getElementById("result-video").style.display = "none";

  const form = new FormData();
  form.append("video", file);

  // 백엔드 업로드 API 호출
  fetch(`${API}/api/external/upload`, {
    method: "POST",
    body: form,
  })
    .then((r) => {
      if (!r.ok) {
        throw new Error("업로드 실패");
      }
      return r.json();
    })
    .then((data) => {
      jobId = data.job_id;
      console.log("✅ 업로드 완료! Job ID:", jobId);
      pollStatus();
    })
    .catch((err) => {
      console.error("❌ 업로드 실패:", err);
      alert("업로드 실패: " + err.message);
      location.reload();
    });
}

function pollStatus() {
  if (pollInterval) clearInterval(pollInterval);

  // 1초마다 상태 확인
  pollInterval = setInterval(() => {
    fetch(`${API}/api/external/status/${jobId}`)
      .then((r) => {
        if (!r.ok) {
          throw new Error("상태 조회 실패");
        }
        return r.json();
      })
      .then((s) => {
        console.log("📊 진행률:", s.progress + "%", "SDLP:", s.sdlp);

        // 진행률 표시
        document.getElementById("progress-text").textContent = s.progress + "%";

        // 실시간 SDLP, Risk Score 업데이트
        if (s.sdlp !== undefined) {
          document.getElementById("sdlp").textContent = s.sdlp.toFixed(3) + "m";
        }
        if (s.risk_score !== undefined) {
          document.getElementById("risk").textContent = s.risk_score + "/100";
        }

        // 완료
        if (s.done && s.result_video_url) {
          clearInterval(pollInterval);
          console.log("✅ 처리 완료!");
          showResult(s);
        }

        // 실패
        if (s.status === "failed") {
          clearInterval(pollInterval);
          console.error("❌ 처리 실패:", s.error);
          alert("처리 실패: " + s.error);
          location.reload();
        }
      })
      .catch((err) => {
        console.error("❌ 상태 조회 실패:", err);
      });
  }, 1000);
}
/* ============================
 *  내부 카메라 실시간 상태 업데이트
 * ============================ */

function startInsideStatusPolling() {
  // 0.5초마다 내부 상태 조회
  setInterval(() => {
    fetch(`${API}/api/inside/status`)
      .then((r) => {
        if (!r.ok) throw new Error("내부 상태 조회 실패");
        return r.json();
      })
      .then(updateInsideUI)
      .catch((err) => console.error("❌ 내부 상태 조회 실패:", err));
  }, 500);
}

function updateInsideUI(status) {
  // 1) 숫자 값 업데이트
  const pitchEl = document.getElementById("pitch");
  const eyeEl = document.getElementById("eye_sec");
  const blushEl = document.getElementById("flushed_val");
  const riskEl = document.getElementById("risk_text");

  if (pitchEl && status.pitch !== undefined)
    pitchEl.textContent = status.pitch.toFixed(1);

  if (eyeEl && status.eye_closed_sec !== undefined)
    eyeEl.textContent = status.eye_closed_sec.toFixed(1);

  if (blushEl && status.flushed_value !== undefined)
    blushEl.textContent = status.flushed_value.toFixed(1);

  // 2) 위험도 UI 업데이트
  if (!riskEl) return;

  riskEl.className = ""; // 기존 class 제거

  if (status.risk_level === "NORMAL") {
    riskEl.textContent = "운전자 상태: 정상";
    riskEl.style.color = "green";
  } else if (status.risk_level === "SUSPECT") {
    riskEl.textContent = "운전자 상태: 음주운전 의심";
    riskEl.style.color = "orange";
  } else if (status.risk_level === "DANGER") {
    riskEl.textContent = "운전자 상태: 음주운전 위험";
    riskEl.style.color = "red";
  } else {
    riskEl.textContent = "운전자 상태: 확인 중";
    riskEl.style.color = "gray";
  }
}

function showResult(status) {
  // 로딩 숨기고 영상 표시
  document.getElementById("loading-area").style.display = "none";
  const video = document.getElementById("result-video");

  // 영상 URL 설정 (캐시 방지)
  video.src = API + status.result_video_url + "?t=" + Date.now();
  video.style.display = "block";
  video.play();

  // 최종 판정 텍스트
  document.getElementById("verdict").textContent = status.verdict;

  // 판정에 따른 색상 스타일
  const verdictEl = document.getElementById("verdict");
  verdictEl.className = "status";

  if (status.risk_score < 30) {
    verdictEl.classList.add("normal");
  } else if (status.risk_score < 70) {
    verdictEl.classList.add("warning");
  } else {
    verdictEl.classList.add("danger");
  }

  // 경고 팝업 (위험한 경우)
  if (status.alert) {
    alert("⚠️ 경고: " + status.message);

    // 화면 깜빡임 효과
    document.body.style.backgroundColor = "rgba(255, 0, 0, 0.3)";
    setTimeout(() => {
      document.body.style.backgroundColor = "";
    }, 2000);
  }

  // 영상 클릭 시 다시 업로드 가능
  video.onclick = () => {
    if (confirm("다시 영상을 업로드하시겠습니까?")) {
      location.reload();
    }
  };

  console.log("🎉 최종 판정:", status.verdict);
}
