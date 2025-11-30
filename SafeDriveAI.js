/**
 * [신규] 페이지 로드 시 즉시 웹캠을 연결하는 함수
 * @param {string} placeholderId - 교체될 div의 ID
 */
async function loadWebcamOnPageLoad(placeholderId) {
    const placeholder = document.getElementById(placeholderId);
    if (!placeholder) return;

    try {
        // 1. (클릭 없이) 즉시 사용자에게 웹캠 접근 권한을 요청합니다.
        const stream = await navigator.mediaDevices.getUserMedia({ 
            video: true, 
            audio: false 
        });

        // 2. 새로운 <video> 태그를 만듭니다.
        const videoPlayer = document.createElement('video');
        videoPlayer.className = 'video-player';
        videoPlayer.autoplay = true;
        videoPlayer.muted = true;
        videoPlayer.playsInline = true;
        videoPlayer.srcObject = stream;

        // 3. placeholder를 video로 교체
        placeholder.replaceWith(videoPlayer);

    } catch (err) {
        console.error("웹캠 접근 실패:", err);
        placeholder.innerHTML = "<p>웹캠 시작 실패<br>(카메라 권한을 허용해주세요)</p>";
    }
}


/**
 * [수정됨] 클릭 가능한 placeholder(div)와 숨겨진 file input을 연결하는 함수
 * - 클릭 시 파일 탐색기 열기
 * - 파일 선택 시: 로딩창 표시 + 백엔드 업로드 (원본 재생 제거)
 */
function setupClickableVideoUpload(placeholderId, inputId) {
    const fileInput = document.getElementById(inputId);
    if (!fileInput) return;

    const setupClickListener = () => {
        const clickableElement = document.getElementById(placeholderId);
        if (clickableElement) {
            clickableElement.addEventListener('click', () => {
                fileInput.click();
            });
        }
    };

    fileInput.addEventListener('change', (event) => {
        const file = event.target.files[0];
        if (!file) return;

        // --- (1) 로딩창 표시 (원본 영상 재생하지 않음!) ---
        showLoadingScreen(placeholderId);
        setRightStatus("🚗 분석중입니다... 잠시만 기다려 주세요.");

        // --- (2) FastAPI 백엔드로 파일 업로드 & 분석 요청 ---
        uploadAndProcess(file).catch(err => {
            console.error(err);
            setRightStatus("❌ 업로드 실패: 서버를 확인해주세요.");
            
            // 에러 발생 시 다시 클릭 가능하도록
            resetPlaceholder(placeholderId);
        });
    });

    setupClickListener();
}


/**
 * 로딩 화면 표시
 */
function showLoadingScreen(placeholderId) {
    const currentElement = document.getElementById(placeholderId);
    if (!currentElement) return;

    // 로딩 화면 생성
    const loadingDiv = document.createElement('div');
    loadingDiv.id = placeholderId;
    loadingDiv.className = 'video-placeholder';
    loadingDiv.style.display = 'flex';
    loadingDiv.style.flexDirection = 'column';
    loadingDiv.style.alignItems = 'center';
    loadingDiv.style.justifyContent = 'center';
    loadingDiv.style.minHeight = '300px';
    loadingDiv.style.backgroundColor = '#2c3e50';
    loadingDiv.style.color = '#fff';
    
    loadingDiv.innerHTML = `
        <div style="text-align: center;">
            <div style="
                border: 4px solid #f3f3f3;
                border-top: 4px solid #3498db;
                border-radius: 50%;
                width: 60px;
                height: 60px;
                animation: spin 1s linear infinite;
                margin: 0 auto 20px;
            "></div>
            <p style="font-size: 18px; margin: 10px 0;">🚗 영상 분석 중...</p>
            <p style="font-size: 14px; color: #bdc3c7;">차선 검출 및 주행 패턴 분석 진행 중</p>
        </div>
        <style>
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    `;

    currentElement.replaceWith(loadingDiv);
}


/**
 * 에러 시 placeholder 초기화
 */
function resetPlaceholder(placeholderId) {
    const currentElement = document.getElementById(placeholderId);
    if (!currentElement) return;

    const placeholder = document.createElement('div');
    placeholder.id = placeholderId;
    placeholder.className = 'video-placeholder';
    placeholder.style.cursor = 'pointer';
    placeholder.innerHTML = '<p>클릭해서 비디오 업로드</p>';

    currentElement.replaceWith(placeholder);
    
    // 클릭 이벤트 다시 연결
    setupClickableVideoUpload(placeholderId, 'upload-right');
}


/* ============================================================
   ⬇️  아래는 FastAPI 백엔드와 통신 관련 코드
   ============================================================ */

/**
 * 백엔드에 파일 업로드 요청 후 job_id 반환받기
 */
async function uploadAndProcess(file) {
    const form = new FormData();
    form.append("video", file);

    const res = await fetch("http://127.0.0.1:8000/api/process", {
        method: "POST",
        body: form
    });
    const data = await res.json();

    if (!res.ok) {
        throw new Error(data.error || "Upload failed");
    }

    pollStatus(data.job_id); // 상태 확인 시작
}

/**
 * FastAPI에서 처리 완료될 때까지 1.5초 간격으로 상태 확인
 */
async function pollStatus(jobId) {
    setRightStatus("⏳ 분석 중... (처리 상태 확인 중)");

    const timer = setInterval(async () => {
        try {
            const r = await fetch(`http://127.0.0.1:8000/api/status/${jobId}`);
            const s = await r.json();

            if (s.done) {
                clearInterval(timer);
                
                // 분석 완료 후 처리된 영상만 표시
                const url = `http://127.0.0.1:8000/api/result/${jobId}`;
                setRightVideoSrc(url);
                setRightStatus("✅ 분석 완료");
            } else if (s.status === 'error') {
                clearInterval(timer);
                setRightStatus(`❌ 분석 실패: ${s.error || '알 수 없는 오류'}`);
                resetPlaceholder('placeholder-right');
            } else {
                // 진행률 표시 (있다면)
                if (s.progress) {
                    setRightStatus(`⏳ 분석 중... ${s.progress}%`);
                }
            }
        } catch (e) {
            console.error(e);
        }
    }, 1500);
}

/**
 * 우측 비디오 영역에 백엔드 결과 비디오 표시 (처리된 영상만!)
 */
function setRightVideoSrc(url) {
    const placeholderOrVideo = document.getElementById("placeholder-right");
    
    // 기존 요소를 비디오로 교체
    const videoEl = document.createElement("video");
    videoEl.id = "placeholder-right";
    videoEl.className = "video-player";
    videoEl.controls = true;
    videoEl.autoplay = true;
    videoEl.muted = false;
    videoEl.src = url;
    
    placeholderOrVideo.replaceWith(videoEl);
    
    // 재생 시작
    videoEl.play().catch(err => {
        console.error("Video playback failed:", err);
        setRightStatus("⚠️ 영상 재생 실패");
    });
    
    // 클릭하면 다시 업로드 가능하도록
    videoEl.addEventListener('click', () => {
        document.getElementById('upload-right').click();
    });
}

/**
 * 상태 텍스트 표시 (우측 info-section 내부)
 */
function setRightStatus(text) {
    let infoBox = document.querySelector(".right-status");
    if (!infoBox) {
        infoBox = document.createElement("p");
        infoBox.className = "right-status";
        infoBox.style.fontWeight = "bold";
        infoBox.style.fontSize = "16px";
        const panel = document.querySelector(".right-panel .info-section");
        panel?.appendChild(infoBox);
    }
    infoBox.textContent = text;
}


/* ============================================================
   페이지 로드 시 실행
   ============================================================ */

// [좌측] 웹캠 자동 실행
loadWebcamOnPageLoad('placeholder-left');

// [우측] 클릭 기반 업로드 연결
setupClickableVideoUpload('placeholder-right', 'upload-right');