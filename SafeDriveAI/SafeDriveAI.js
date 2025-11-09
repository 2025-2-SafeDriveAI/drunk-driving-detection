/**
 * [신규] 페이지 로드 시 즉시 웹캠을 연결하는 함수
 * @param {string} placeholderId - 교체될 div의 ID
 */
async function loadWebcamOnPageLoad(placeholderId) {
    const placeholder = document.getElementById(placeholderId);
    if (!placeholder) return; // 해당 ID의 요소가 없으면 종료

    try {
        // 1. (클릭 없이) 즉시 사용자에게 웹캠 접근 권한을 요청합니다.
        const stream = await navigator.mediaDevices.getUserMedia({ 
            video: true, 
            audio: false 
        });

        // 2. 새로운 <video> 태그를 만듭니다.
        const videoPlayer = document.createElement('video');
        videoPlayer.className = 'video-player'; // CSS 스타일 적용
        videoPlayer.autoplay = true; // 자동 재생
        videoPlayer.muted = true;    // (자동 재생 정책상 필요)
        videoPlayer.playsInline = true; 

        // 3. video의 'srcObject'에 웹캠 스트림을 연결합니다.
        videoPlayer.srcObject = stream;

        // 4. 기존 placeholder(div)를 새로 만든 videoPlayer(video)로 교체합니다.
        placeholder.replaceWith(videoPlayer);

    } catch (err) {
        // 5. 사용자가 권한을 거부했거나 에러가 발생한 경우
        console.error("웹캠 접근 실패:", err);
        // div의 텍스트를 에러 메시지로 변경
        placeholder.innerHTML = "<p>웹캠 시작 실패<br>(카메라 권한을 허용해주세요)</p>";
    }
}


/**
 * [기존] 클릭 가능한 placeholder(div)와 숨겨진 file input을 연결하는 함수
 * (비디오 변경 기능 포함 - 우측 패널에서 사용)
 * @param {string} placeholderId - 사용자가 클릭할 div 또는 video의 ID
 * @param {string} inputId - 숨겨진 <input type="file">의 ID
 */
function setupClickableVideoUpload(placeholderId, inputId) {
    // ... (이 함수의 내용은 이전과 동일합니다) ...
    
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

        const videoURL = URL.createObjectURL(file);
        const currentElement = document.getElementById(placeholderId);
        if (!currentElement) return;

        if (currentElement.tagName === 'DIV') {
            const videoPlayer = document.createElement('video');
            videoPlayer.src = videoURL;
            videoPlayer.className = 'video-player';
            videoPlayer.controls = true;
            videoPlayer.autoplay = true;
            videoPlayer.muted = true;
            videoPlayer.loop = true;
            videoPlayer.id = placeholderId;

            videoPlayer.addEventListener('click', () => {
                fileInput.click();
            });

            currentElement.replaceWith(videoPlayer);
        } else if (currentElement.tagName === 'VIDEO') {
            currentElement.src = videoURL;
            currentElement.play();
        }
    });

    setupClickListener();
}


// --- 스크립트 실행 (변경된 부분) ---
// 페이지가 로드되면 즉시 각 기능을 실행합니다.

// [좌측] 페이지가 로드되자마자 웹캠 실행
loadWebcamOnPageLoad('placeholder-left');

// [우측] placeholder-right에는 클릭 기반 파일 업로드 기능을 연결
setupClickableVideoUpload('placeholder-right', 'upload-right');