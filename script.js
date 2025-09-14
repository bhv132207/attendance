// Global variables
let currentStream = null;
let capturedPhotos = [];
let selectedPhotos = [];
const maxPhotos = 10;
// Use a relative path for the API to work with hosting proxies,
// or set this to your deployed backend URL.
const API_BASE_URL = 'https://psna-attendance-backend.onrender.com/api'; // <-- This should be your live Render URL
let isRefreshing = false;
let startY = 0;
let pullDistance = 0;
const pullThreshold = 100;

// Global functions for photo management
function updatePhotosDisplay() {
    const grid = document.getElementById('selected-photos-grid');
    const countDisplay = document.getElementById('photo-count-display');
    const processBtn = document.getElementById('process-multiple-photos');
    
    if (!grid || !countDisplay || !processBtn) {
        console.error('Photo display elements not found');
        return;
    }
    
    countDisplay.textContent = selectedPhotos.length;
    
    grid.innerHTML = selectedPhotos.map((photo, index) => `
        <div class="photo-item">
            <img src="${photo.data}" alt="Photo ${index + 1}">
            <button class="photo-remove" onclick="removePhoto(${photo.id})">
                <i class="fas fa-times"></i>
            </button>
            <div class="photo-label">Photo ${index + 1}</div>
        </div>
    `).join('');
    
    processBtn.style.display = selectedPhotos.length > 0 ? 'block' : 'none';
}

function removePhoto(photoId) {
    selectedPhotos = selectedPhotos.filter(photo => photo.id !== photoId);
    updatePhotosDisplay();
    
    if (selectedPhotos.length === 0) {
        const section = document.getElementById('multiple-photos-section');
        if (section) section.style.display = 'none';
    }
    
    showNotification('Photo removed', 'info');
}

// Loading animation functions
function showLoading(message = 'Loading...') {
    const overlay = document.getElementById('loading-overlay');
    const messageEl = document.getElementById('loading-message');
    
    if (overlay && messageEl) {
        messageEl.textContent = message;
        overlay.classList.add('show');
    }
}

function hideLoading() {
    const overlay = document.getElementById('loading-overlay');
    if (overlay) {
        overlay.classList.remove('show');
    }
}

// Page navigation with loading
function showPage(pageId, skipLoading = false) {
    // Stop any active camera streams when navigating away
    if (currentStream) {
        stopCamera();
    }
    
    // Immediate navigation for back button or skip loading
    if (skipLoading || pageId === 'home-page') {
        document.querySelectorAll('.page').forEach(page => {
            page.classList.remove('active');
        });
        document.getElementById(pageId).classList.add('active');
        return;
    }
    
    // Show loading for menu navigation
    let loadingMessage = 'Loading...';
    switch(pageId) {
        case 'mark-attendance':
            loadingMessage = 'Initializing Face Recognition...';
            break;
        case 'student-registration':
            loadingMessage = 'Setting up Registration...';
            break;
        case 'attendance-report':
            loadingMessage = 'Loading Reports...';
            break;
    }
    
    showLoading(loadingMessage);
    
    // Show page after loading delay
    setTimeout(() => {
        document.querySelectorAll('.page').forEach(page => {
            page.classList.remove('active');
        });
        document.getElementById(pageId).classList.add('active');
        hideLoading();
    }, 2000);
}

// Immediate back navigation
function goBack(pageId) {
    showPage(pageId, true);
}

// Refresh page functionality
function refreshPage(pageId) {
    const refreshBtn = document.querySelector(`#${pageId} .refresh-btn`);
    
    // Add spinning animation
    if (refreshBtn) {
        refreshBtn.style.animation = 'spin 1s linear';
        setTimeout(() => {
            refreshBtn.style.animation = '';
        }, 1000);
    }
    
    // Show notification
    showNotification('Refreshing page...', 'info', 1000);
    
    // Refresh specific page content immediately
    switch(pageId) {
        case 'student-registration':
            if (typeof resetRegistrationForm === 'function') {
                resetRegistrationForm();
            }
            break;
        case 'mark-attendance':
            resetAttendancePage();
            break;
        case 'attendance-report':
            resetReportPage();
            break;
    }
    
    setTimeout(() => {
        showNotification('Page refreshed successfully!', 'success');
    }, 1000);
}

// Reset functions for each page
function resetAttendancePage() {
    try {
        // Reset form values
        const yearSelect = document.getElementById('attendance-year');
        const sectionSelect = document.getElementById('attendance-section');
        
        if (yearSelect) yearSelect.value = '';
        if (sectionSelect) sectionSelect.value = '';
        
        // Hide results and camera
        const results = document.getElementById('attendance-results');
        const camera = document.getElementById('attendance-camera');
        const multiplePhotos = document.getElementById('multiple-photos-section');
        
        if (results) results.style.display = 'none';
        if (camera) camera.style.display = 'none';
        if (multiplePhotos) multiplePhotos.style.display = 'none';
        
        // Clear selected photos
        selectedPhotos = [];
        if (typeof updatePhotosDisplay === 'function') {
            updatePhotosDisplay();
        }
        
        // Stop camera if active
        if (typeof stopCamera === 'function') {
            stopCamera();
        }
        
        console.log('Attendance page refreshed');
    } catch (error) {
        console.error('Error refreshing attendance page:', error);
    }
}

function resetReportPage() {
    try {
        // Reset form values
        const dateInput = document.getElementById('report-date');
        const yearSelect = document.getElementById('report-year');
        const sectionSelect = document.getElementById('report-section');
        
        if (dateInput) dateInput.value = '';
        if (yearSelect) yearSelect.value = '';
        if (sectionSelect) sectionSelect.value = '';
        
        // Hide results
        const reportResults = document.getElementById('report-results');
        const studentsResults = document.getElementById('all-students-results');
        
        if (reportResults) reportResults.style.display = 'none';
        if (studentsResults) studentsResults.style.display = 'none';
        
        console.log('Report page refreshed');
    } catch (error) {
        console.error('Error refreshing report page:', error);
    }
}

// Button loading state management
function setButtonLoading(button, isLoading, loadingText = 'Loading...') {
    if (!button) return;
    
    if (isLoading) {
        button.dataset.originalText = button.innerHTML;
        button.innerHTML = `<i class="fas fa-spinner fa-spin" style="margin-right: 8px;"></i>${loadingText}`;
        button.disabled = true;
        button.classList.add('loading');
    } else {
        button.innerHTML = button.dataset.originalText || button.innerHTML;
        button.disabled = false;
        button.classList.remove('loading');
    }
}

// Pull to refresh functionality
function initPullToRefresh() {
    const container = document.querySelector('.container');
    let refreshIndicator = null;
    
    function createRefreshIndicator() {
        if (refreshIndicator) return;
        
        refreshIndicator = document.createElement('div');
        refreshIndicator.className = 'refresh-indicator';
        refreshIndicator.innerHTML = `
            <div class="refresh-content">
                <i class="fas fa-arrow-down refresh-arrow"></i>
                <span class="refresh-text">Pull to refresh</span>
            </div>
        `;
        container.insertBefore(refreshIndicator, container.firstChild);
    }
    
    function removeRefreshIndicator() {
        if (refreshIndicator) {
            refreshIndicator.remove();
            refreshIndicator = null;
        }
    }
    
    container.addEventListener('touchstart', (e) => {
        if (container.scrollTop === 0 && !isRefreshing) {
            startY = e.touches[0].clientY;
        }
    }, { passive: true });
    
    container.addEventListener('touchmove', (e) => {
        if (container.scrollTop === 0 && !isRefreshing && startY > 0) {
            const currentY = e.touches[0].clientY;
            pullDistance = Math.max(0, currentY - startY);
            
            if (pullDistance > 20) {
                createRefreshIndicator();
                
                const progress = Math.min(pullDistance / pullThreshold, 1);
                refreshIndicator.style.transform = `translateY(${pullDistance * 0.5}px)`;
                refreshIndicator.style.opacity = progress;
                
                const arrow = refreshIndicator.querySelector('.refresh-arrow');
                const text = refreshIndicator.querySelector('.refresh-text');
                
                if (pullDistance >= pullThreshold) {
                    arrow.style.transform = 'rotate(180deg)';
                    text.textContent = 'Release to refresh';
                    refreshIndicator.classList.add('ready');
                } else {
                    arrow.style.transform = 'rotate(0deg)';
                    text.textContent = 'Pull to refresh';
                    refreshIndicator.classList.remove('ready');
                }
            }
        }
    }, { passive: true });
    
    container.addEventListener('touchend', () => {
        if (pullDistance >= pullThreshold && !isRefreshing) {
            performRefresh();
        } else {
            removeRefreshIndicator();
        }
        
        startY = 0;
        pullDistance = 0;
    }, { passive: true });
    
    async function performRefresh() {
        if (isRefreshing) return;
        
        isRefreshing = true;
        
        if (refreshIndicator) {
            const arrow = refreshIndicator.querySelector('.refresh-arrow');
            const text = refreshIndicator.querySelector('.refresh-text');
            
            arrow.className = 'fas fa-spinner fa-spin';
            text.textContent = 'Refreshing...';
            refreshIndicator.style.transform = 'translateY(60px)';
        }
        
        try {
            await new Promise(resolve => setTimeout(resolve, 1500));
            
            const activePage = document.querySelector('.page.active');
            if (activePage) {
                const pageId = activePage.id;
                
                switch (pageId) {
                    case 'attendance-report':
                        const year = document.getElementById('report-year')?.value;
                        const section = document.getElementById('report-section')?.value;
                        if (year && section) {
                            await viewLatestAttendance();
                        }
                        break;
                    case 'mark-attendance':
                        const results = document.getElementById('attendance-results');
                        if (results) results.style.display = 'none';
                        break;
                    case 'student-registration':
                        resetRegistrationForm();
                        break;
                }
            }
            
        } catch (error) {
            console.error('Refresh error:', error);
        } finally {
            isRefreshing = false;
            removeRefreshIndicator();
        }
    }
}

// Student Registration functionality
document.addEventListener('DOMContentLoaded', function() {
    // Add loading and refresh styles
    const styles = `
        <style>
        .refresh-indicator {
            position: absolute;
            top: -80px;
            left: 0;
            right: 0;
            height: 80px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(145deg, #1a1a1a, #2d2d2d);
            border-radius: 0 0 15px 15px;
            opacity: 0;
            transition: all 0.3s ease;
            z-index: 1000;
        }
        
        .refresh-content {
            display: flex;
            flex-direction: column;
            align-items: center;
            color: #ffffff;
        }
        
        .refresh-arrow {
            font-size: 20px;
            color: #00d4ff;
            transition: transform 0.3s ease;
            margin-bottom: 5px;
        }
        
        .refresh-text {
            font-size: 12px;
            color: #cccccc;
        }
        
        .refresh-indicator.ready {
            background: linear-gradient(145deg, #0d4f3c, #1a7a5e);
        }
        
        .refresh-indicator.ready .refresh-arrow {
            color: #00ff88;
        }
        
        .btn-primary.loading,
        .btn-secondary.loading,
        .btn-danger.loading,
        .btn-submit.loading,
        .btn-capture.loading {
            opacity: 0.7;
            cursor: not-allowed;
        }
        </style>
    `;
    document.head.insertAdjacentHTML('beforeend', styles);
    const startCameraBtn = document.getElementById('start-camera');
    const capturePhotoBtn = document.getElementById('capture-photo');
    const stopCameraBtn = document.getElementById('stop-camera');
    const video = document.getElementById('video');
    const canvas = document.getElementById('canvas');
    const photoCountSpan = document.getElementById('photo-count');
    const capturedPhotosDiv = document.getElementById('captured-photos');
    const registrationForm = document.getElementById('registration-form');

    // Camera controls for registration
    startCameraBtn.addEventListener('click', async function() {
        setButtonLoading(startCameraBtn, true, 'Starting Camera...');
        try {
            // Check if getUserMedia is supported
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                // Fallback for older browsers
                const getUserMedia = navigator.getUserMedia || navigator.webkitGetUserMedia || navigator.mozGetUserMedia;
                if (!getUserMedia) {
                    alert('Camera not supported in this browser. Please use Chrome, Firefox, or Safari.');
                    return;
                }
                
                getUserMedia.call(navigator, { video: true }, function(stream) {
                    currentStream = stream;
                    video.srcObject = stream;
                    startCameraBtn.disabled = true;
                    capturePhotoBtn.disabled = false;
                    stopCameraBtn.disabled = false;
                }, function(error) {
                    alert('Error accessing camera: ' + error.message);
                });
            } else {
                // Modern browsers
                currentStream = await navigator.mediaDevices.getUserMedia({ 
                    video: { facingMode: 'user' } 
                });
                video.srcObject = currentStream;
                
                setButtonLoading(startCameraBtn, false);
                startCameraBtn.disabled = true;
                capturePhotoBtn.disabled = false;
                stopCameraBtn.disabled = false;
            }
        } catch (error) {
            setButtonLoading(startCameraBtn, false);
            alert('Error accessing camera: ' + error.message);
        }
    });

    capturePhotoBtn.addEventListener('click', function() {
        setButtonLoading(capturePhotoBtn, true, 'Capturing...');
        if (capturedPhotos.length < 5) {
            const context = canvas.getContext('2d');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            context.drawImage(video, 0, 0);
            
            const photoData = canvas.toDataURL('image/jpeg', 0.8);
            capturedPhotos.push(photoData);
            
            // Display captured photo
            const img = document.createElement('img');
            img.src = photoData;
            capturedPhotosDiv.appendChild(img);
            
            photoCountSpan.textContent = `${capturedPhotos.length}/5 Photos Captured`;
            
            setButtonLoading(capturePhotoBtn, false);
            
            if (capturedPhotos.length === 5) {
                capturePhotoBtn.disabled = true;
                alert('All 5 photos captured successfully!');
            }
        }
    });

    stopCameraBtn.addEventListener('click', stopCamera);

    // Registration form submission
    registrationForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Show loading animation
        const submitBtn = document.querySelector('.btn-submit');
        const originalText = submitBtn.innerHTML;
        submitBtn.innerHTML = `
            <i class="fas fa-spinner fa-spin" style="margin-right: 8px;"></i>
            Registering Student...
        `;
        submitBtn.disabled = true;
        
        // Allow registration without photos for testing
        if (capturedPhotos.length === 0) {
            const proceed = await showConfirm('No photos captured. Register without photos for testing?', 'Yes, Continue');
            if (!proceed) {
                submitBtn.innerHTML = originalText;
                submitBtn.disabled = false;
                return;
            }
            
            // Add dummy photos for testing
            for (let i = 0; i < 5; i++) {
                capturedPhotos.push('data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdABmX/9k=');
            }
        }
        
        const studentData = {
            name: document.getElementById('student-name').value,
            rollNumber: document.getElementById('roll-number').value,
            section: document.getElementById('section').value,
            year: document.getElementById('year').value,
            phoneNumber: document.getElementById('phone-number').value,
            photos: capturedPhotos.length > 0 ? capturedPhotos : ['test-photo-1', 'test-photo-2', 'test-photo-3', 'test-photo-4', 'test-photo-5']
        };
        
        try {
            const response = await fetch(`${API_BASE_URL}/register-student`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(studentData)
            });
            
            const result = await response.json();
            
            if (result.success) {
                submitBtn.innerHTML = `
                    <i class="fas fa-check" style="margin-right: 8px; color: #00ff88;"></i>
                    Registration Successful!
                `;
                setTimeout(() => {
                    showNotification('Student registered successfully!', 'success');
                    resetRegistrationForm();
                    showPage('home-page');
                }, 1000);
            } else {
                submitBtn.innerHTML = originalText;
                submitBtn.disabled = false;
                alert('Error: ' + result.error);
            }
        } catch (error) {
            submitBtn.innerHTML = originalText;
            submitBtn.disabled = false;
            alert('Network error: ' + error.message);
        }
    });

    // Mark Attendance functionality
    const takeClassPhotoBtn = document.getElementById('take-class-photo');
    const uploadClassPhotoBtn = document.getElementById('upload-class-photo');
    const addMorePhotosBtn = document.getElementById('add-more-photos');
    const fileInput = document.getElementById('file-input');
    const multipleFileInput = document.getElementById('multiple-file-input');
    const attendanceVideo = document.getElementById('attendance-video');
    const attendanceCanvas = document.getElementById('attendance-canvas');
    const captureClassPhotoBtn = document.getElementById('capture-class-photo');
    const attendanceCameraDiv = document.getElementById('attendance-camera');
    
    console.log('Add More Photos button:', addMorePhotosBtn);
    console.log('Multiple file input:', multipleFileInput);

    takeClassPhotoBtn.addEventListener('click', async function() {
        const year = document.getElementById('attendance-year').value;
        const section = document.getElementById('attendance-section').value;
        
        if (!year || !section) {
            alert('Please select year and section first.');
            return;
        }
        
        setButtonLoading(takeClassPhotoBtn, true, 'Starting Camera...');
        try {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                const getUserMedia = navigator.getUserMedia || navigator.webkitGetUserMedia || navigator.mozGetUserMedia;
                if (!getUserMedia) {
                    alert('Camera not supported in this browser.');
                    return;
                }
                
                getUserMedia.call(navigator, { video: true }, function(stream) {
                    currentStream = stream;
                    attendanceVideo.srcObject = stream;
                    attendanceCameraDiv.style.display = 'block';
                }, function(error) {
                    alert('Error accessing camera: ' + error.message);
                });
            } else {
                currentStream = await navigator.mediaDevices.getUserMedia({ 
                    video: { facingMode: 'environment' } 
                });
                attendanceVideo.srcObject = currentStream;
                attendanceCameraDiv.style.display = 'block';
                setButtonLoading(takeClassPhotoBtn, false);
            }
        } catch (error) {
            setButtonLoading(takeClassPhotoBtn, false);
            alert('Error accessing camera: ' + error.message);
        }
    });

    captureClassPhotoBtn.addEventListener('click', function() {
        setButtonLoading(captureClassPhotoBtn, true, 'Processing...');
        const context = attendanceCanvas.getContext('2d');
        attendanceCanvas.width = attendanceVideo.videoWidth;
        attendanceCanvas.height = attendanceVideo.videoHeight;
        context.drawImage(attendanceVideo, 0, 0);
        
        const photoData = attendanceCanvas.toDataURL('image/jpeg', 0.8);
        setButtonLoading(captureClassPhotoBtn, false);
        processAttendance(photoData);
        
        stopCamera();
        attendanceCameraDiv.style.display = 'none';
    });

    uploadClassPhotoBtn.addEventListener('click', function() {
        const year = document.getElementById('attendance-year').value;
        const section = document.getElementById('attendance-section').value;
        
        if (!year || !section) {
            alert('Please select year and section first.');
            return;
        }
        
        setButtonLoading(uploadClassPhotoBtn, true, 'Opening...');
        fileInput.click();
        setTimeout(() => setButtonLoading(uploadClassPhotoBtn, false), 500);
    });

    fileInput.addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = function(e) {
                processAttendance(e.target.result);
            };
            reader.readAsDataURL(file);
        }
    });
    
    // Add More Photos functionality
    if (addMorePhotosBtn) {
        addMorePhotosBtn.addEventListener('click', function(e) {
            e.preventDefault();
            console.log('Add More Photos button clicked');
            const year = document.getElementById('attendance-year').value;
            const section = document.getElementById('attendance-section').value;
            
            if (!year || !section) {
                showNotification('Please select year and section first.', 'warning');
                return;
            }
            
            console.log('Triggering file input click');
            if (multipleFileInput) {
                multipleFileInput.click();
            } else {
                console.error('Multiple file input not found!');
            }
        });
        
        // Also add click handler directly to ensure it works
        addMorePhotosBtn.onclick = function(e) {
            e.preventDefault();
            const year = document.getElementById('attendance-year').value;
            const section = document.getElementById('attendance-section').value;
            
            if (!year || !section) {
                showNotification('Please select year and section first.', 'warning');
                return;
            }
            
            if (multipleFileInput) {
                multipleFileInput.click();
            }
        };
    } else {
        console.error('Add More Photos button not found!');
        // Try to find it again after a delay
        setTimeout(() => {
            const btn = document.getElementById('add-more-photos');
            if (btn) {
                console.log('Found Add More Photos button on retry');
                btn.onclick = function(e) {
                    e.preventDefault();
                    const year = document.getElementById('attendance-year').value;
                    const section = document.getElementById('attendance-section').value;
                    
                    if (!year || !section) {
                        showNotification('Please select year and section first.', 'warning');
                        return;
                    }
                    
                    const input = document.getElementById('multiple-file-input');
                    if (input) {
                        input.click();
                    }
                };
            }
        }, 1000);
    }
    
    if (multipleFileInput) {
        multipleFileInput.addEventListener('change', function(e) {
            console.log('Multiple file input changed, files:', e.target.files.length);
            const files = Array.from(e.target.files);
            
            if (files.length === 0) return;
            
            // Check if adding these files would exceed the limit
            if (selectedPhotos.length + files.length > maxPhotos) {
                showNotification(`You can only select up to ${maxPhotos} photos. Currently selected: ${selectedPhotos.length}`, 'warning');
                return;
            }
            
            // Process each file
            let processedCount = 0;
            files.forEach((file, index) => {
                const reader = new FileReader();
                reader.onload = function(e) {
                    selectedPhotos.push({
                        data: e.target.result,
                        name: file.name,
                        id: Date.now() + index
                    });
                    
                    processedCount++;
                    console.log(`Processed ${processedCount}/${files.length} files`);
                    
                    updatePhotosDisplay();
                    
                    // Show the multiple photos section
                    document.getElementById('multiple-photos-section').style.display = 'block';
                    
                    if (processedCount === files.length) {
                        showNotification(`${files.length} photos added successfully!`, 'success');
                    }
                };
                reader.readAsDataURL(file);
            });
            
            // Clear the input
            multipleFileInput.value = '';
        });
    } else {
        console.error('Multiple file input not found!');
    }
    
    // Clear all photos
    const clearPhotosBtn = document.getElementById('clear-photos');
    if (clearPhotosBtn) {
        clearPhotosBtn.addEventListener('click', function() {
            selectedPhotos = [];
            updatePhotosDisplay();
            document.getElementById('multiple-photos-section').style.display = 'none';
            showNotification('All photos cleared', 'info');
        });
    }
    
    // Process multiple photos
    const processMultipleBtn = document.getElementById('process-multiple-photos');
    if (processMultipleBtn) {
        processMultipleBtn.addEventListener('click', function() {
            if (selectedPhotos.length === 0) {
                showNotification('Please select at least one photo.', 'warning');
                return;
            }
            
            processMultiplePhotos();
        });
    }

    // Report generation
    const generateReportBtn = document.getElementById('generate-report');
    const viewAllStudentsBtn = document.getElementById('view-all-students');
    
    if (generateReportBtn) generateReportBtn.addEventListener('click', () => {
        setButtonLoading(generateReportBtn, true, 'Generating...');
        generateAttendanceReport().finally(() => setButtonLoading(generateReportBtn, false));
    });
    if (viewAllStudentsBtn) viewAllStudentsBtn.addEventListener('click', () => {
        setButtonLoading(viewAllStudentsBtn, true, 'Loading...');
        viewAllStudents().finally(() => setButtonLoading(viewAllStudentsBtn, false));
    });
    
    // Initialize pull to refresh
    initPullToRefresh();
});

function stopCamera() {
    if (currentStream) {
        currentStream.getTracks().forEach(track => track.stop());
        currentStream = null;
    }
    
    // Reset camera controls for registration
    const startCameraBtn = document.getElementById('start-camera');
    const capturePhotoBtn = document.getElementById('capture-photo');
    const stopCameraBtn = document.getElementById('stop-camera');
    
    if (startCameraBtn) {
        startCameraBtn.disabled = false;
        capturePhotoBtn.disabled = true;
        stopCameraBtn.disabled = true;
    }
}

function resetRegistrationForm() {
    try {
        const form = document.getElementById('registration-form');
        if (form) {
            form.reset();
        }
        
        // Reset captured photos
        capturedPhotos = [];
        
        const photoCount = document.getElementById('photo-count');
        const capturedPhotosDiv = document.getElementById('captured-photos');
        
        if (photoCount) photoCount.textContent = '0/5 Photos Captured';
        if (capturedPhotosDiv) capturedPhotosDiv.innerHTML = '';
        
        // Stop camera if active
        if (typeof stopCamera === 'function') {
            stopCamera();
        }
        
        console.log('Registration form reset');
    } catch (error) {
        console.error('Error resetting registration form:', error);
    }
}



// Process multiple photos
async function processMultiplePhotos() {
    const year = document.getElementById('attendance-year').value;
    const section = document.getElementById('attendance-section').value;
    
    // Show loading indicator
    const loadingDiv = document.createElement('div');
    loadingDiv.innerHTML = `
        <div style="text-align: center; padding: 20px; background: linear-gradient(145deg, #1a1a1a, #2d2d2d); border-radius: 15px; margin: 20px 0;">
            <i class="fas fa-spinner fa-spin" style="font-size: 24px; color: #00d4ff; margin-bottom: 10px;"></i>
            <p style="color: #ffffff; margin: 0;">Processing ${selectedPhotos.length} photos...</p>
            <p style="color: #cccccc; font-size: 14px; margin: 5px 0 0 0;">Analyzing faces from all photos and matching with database</p>
        </div>
    `;
    
    const attendanceForm = document.querySelector('.attendance-form');
    attendanceForm.appendChild(loadingDiv);
    
    try { // This now calls the new, more robust endpoint
        const response = await fetch(`${API_BASE_URL}/mark-attendance-multiple`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                year: year,
                section: section,
                classPhotos: selectedPhotos.map(photo => photo.data)
            })
        });
        
        const result = await response.json();
        
        // Remove loading indicator
        loadingDiv.remove();
        
        if (result.success) {
            displayAttendanceResults(
                result.presentStudents,
                result.absentStudents,
                result.totalStudents,
                result.detectedFaces,
                result.averageMatchScore,
                result
            );
            
            // Clear selected photos
            selectedPhotos = [];
            updatePhotosDisplay();
            document.getElementById('multiple-photos-section').style.display = 'none';
            
            // Show success message
            const unregistered = result.unregisteredFaces || 0;
            const registered = result.registeredFaces || 0;
            
            let successMsg = `Attendance marked from ${result.processedPhotos || 0} photos!\n` +
                           `Present: ${result.presentStudents.length}\n` +
                           `Absent: ${result.absentStudents.length}\n` +
                           `Total Registered: ${result.totalStudents}\n` +
                           `Faces Detected: ${result.detectedFaces}\n` +
                           `Registered Faces: ${registered}`;
            
            if (unregistered > 0) {
                successMsg += `\n\n⚠️ WARNING: ${unregistered} unregistered faces detected\n(These people are NOT counted in attendance)`;
            }
            
            setTimeout(async () => {
                const viewReport = await showConfirm(successMsg + '\n\nWould you like to view the attendance report?');
                if (viewReport) {
                    showPage('attendance-report');
                }
            }, 2000);
        } else {
            showNotification('Error: ' + result.error, 'error');
        }
    } catch (error) {
        loadingDiv.remove();
        showNotification('Network error: ' + error.message, 'error');
    }
}

async function processAttendance(photoData) {
    const year = document.getElementById('attendance-year').value;
    const section = document.getElementById('attendance-section').value;
    
    // Show loading indicator
    const loadingDiv = document.createElement('div');
    loadingDiv.innerHTML = `
        <div style="text-align: center; padding: 20px; background: linear-gradient(145deg, #1a1a1a, #2d2d2d); border-radius: 15px; margin: 20px 0;">
            <i class="fas fa-spinner fa-spin" style="font-size: 24px; color: #00d4ff; margin-bottom: 10px;"></i>
            <p style="color: #ffffff; margin: 0;">Processing attendance...</p>
            <p style="color: #cccccc; font-size: 14px; margin: 5px 0 0 0;">Analyzing faces and matching with database</p>
        </div>
    `;
    
    const attendanceForm = document.querySelector('.attendance-form');
    attendanceForm.appendChild(loadingDiv);
    
    try {
        const response = await fetch(`${API_BASE_URL}/mark-attendance`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                year: year,
                section: section,
                classPhoto: photoData
            })
        });
        
        const result = await response.json();
        
        // Remove loading indicator
        loadingDiv.remove();
        
        if (result.success) {
            console.log('Attendance processing result:', result);
            displayAttendanceResults(
                result.presentStudents,
                result.absentStudents,
                result.totalStudents,
                result.detectedFaces,
                result.averageMatchScore,
                result
            );
            
            // Show success message with details
            const unregistered = result.unregisteredFaces || 0;
            const registered = result.registeredFaces || 0;
            
            let successMsg = `Attendance marked successfully!\n` +
                           `Present: ${result.presentStudents.length}\n` +
                           `Absent: ${result.absentStudents.length}\n` +
                           `Total Registered: ${result.totalStudents}\n` +
                           `Faces Detected: ${result.detectedFaces}\n` +
                           `Registered Faces: ${registered}`;
            
            if (unregistered > 0) {
                successMsg += `\n\n⚠️ WARNING: ${unregistered} unregistered faces detected\n(These people are NOT counted in attendance)`;
            }
            
            setTimeout(async () => {
                const viewReport = await showConfirm(successMsg + '\n\nWould you like to view the attendance report?');
                if (viewReport) {
                    showPage('attendance-report');
                }
            }, 2000);
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        loadingDiv.remove();
        alert('Network error: ' + error.message);
    }
}



function displayAttendanceResults(presentStudents, absentStudents, totalStudents, detectedFaces = 0, avgMatchScore = 0, result = {}) {
    document.getElementById('total-students').textContent = totalStudents;
    document.getElementById('present-count').textContent = presentStudents.length;
    document.getElementById('absent-count').textContent = absentStudents.length;
    
    const presentList = document.getElementById('present-list');
    const absentList = document.getElementById('absent-list');
    
    presentList.innerHTML = '';
    absentList.innerHTML = '';
    
    // Add detection info
    const resultsContainer = document.getElementById('attendance-results');
    let detectionInfo = resultsContainer.querySelector('.detection-info');
    if (!detectionInfo) {
        detectionInfo = document.createElement('div');
        detectionInfo.className = 'detection-info';
        detectionInfo.style.cssText = 'text-align: center; margin-bottom: 20px; padding: 10px; background: linear-gradient(145deg, #0f0f0f, #1a1a1a); border-radius: 10px; color: #cccccc; font-size: 14px;';
        resultsContainer.insertBefore(detectionInfo, resultsContainer.firstChild);
    }
    detectionInfo.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span>
                <i class="fas fa-eye" style="color: #00d4ff; margin-right: 5px;"></i>
                Detected ${detectedFaces} faces
            </span>
            <span>
                <i class="fas fa-brain" style="color: #00ff88; margin-right: 5px;"></i>
                Avg Match: ${(avgMatchScore * 100).toFixed(1)}%
            </span>
        </div>
        <div style="margin-top: 8px; display: flex; justify-content: space-between; font-size: 12px;">
            <span style="color: #00ff88;">
                <i class="fas fa-user-check" style="margin-right: 3px;"></i>
                Registered: ${result.registeredFaces || 0}
            </span>
            <span style="color: #ff9800;">
                <i class="fas fa-user-times" style="margin-right: 3px;"></i>
                Unregistered: ${result.unregisteredFaces || 0}
            </span>
        </div>
        <div style="margin-top: 5px; font-size: 11px; color: #888; text-align: center;">
            ${result.recognitionType || 'Advanced'} AI Recognition
        </div>
    `;
    
    presentStudents.forEach((student, index) => {
        const li = document.createElement('li');
        li.innerHTML = `
            <div style="display: flex; align-items: center;">
                <span style="background: #00ff88; color: white; width: 25px; height: 25px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 12px; margin-right: 10px;">${index + 1}</span>
                <div>
                    <strong>${student.name}</strong><br>
                    <small style="color: #00d4ff;">Roll: ${student.rollNumber}</small>
                </div>
            </div>
        `;
        presentList.appendChild(li);
    });
    
    absentStudents.forEach((student, index) => {
        const li = document.createElement('li');
        li.innerHTML = `
            <div style="display: flex; align-items: center;">
                <span style="background: #ff4444; color: white; width: 25px; height: 25px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 12px; margin-right: 10px;">${index + 1}</span>
                <div>
                    <strong>${student.name}</strong><br>
                    <small style="color: #ff4444;">Roll: ${student.rollNumber}</small>
                </div>
            </div>
        `;
        absentList.appendChild(li);
    });
    
    document.getElementById('attendance-results').style.display = 'block';
    
    // Scroll to results
    resultsContainer.scrollIntoView({ behavior: 'smooth' });
}

async function generateAttendanceReport() {
    const date = document.getElementById('report-date').value;
    const year = document.getElementById('report-year').value;
    const section = document.getElementById('report-section').value;
    
    if (!date || !year || !section) {
        alert('Please fill in all fields.');
        return;
    }
    
    await generateReportForDate(date, year, section);
}

async function viewLatestAttendance() {
    const year = document.getElementById('report-year').value;
    const section = document.getElementById('report-section').value;
    
    if (!year || !section) {
        alert('Please select year and section first.');
        return;
    }
    
    try {
        const response = await fetch(`${API_BASE_URL}/get-latest-attendance?year=${year}&section=${section}`);
        const result = await response.json();
        
        if (result.success && result.hasRecord) {
            const attendanceData = result.attendanceData;
            const date = attendanceData.date;
            
            // Update the date field to show the latest date
            document.getElementById('report-date').value = date;
            
            // Generate report for that date
            await generateReportForDate(date, year, section);
        } else {
            alert(result.message || 'No attendance records found for this class.');
        }
    } catch (error) {
        alert('Network error: ' + error.message);
    }
}

async function viewTodayAttendance() {
    const year = document.getElementById('report-year').value;
    const section = document.getElementById('report-section').value;
    
    if (!year || !section) {
        alert('Please select year and section first.');
        return;
    }
    
    const today = new Date().toISOString().split('T')[0];
    await generateReportForDate(today, year, section);
}

async function generateReportForDate(date, year, section) {
    // Hide all students results
    const allStudentsResults = document.getElementById('all-students-results');
    if (allStudentsResults) allStudentsResults.style.display = 'none';
    
    try {
        const response = await fetch(`${API_BASE_URL}/get-report?date=${date}&year=${year}&section=${section}`);
        const result = await response.json();
        
        if (result.success) {
            const reportDateDisplay = document.getElementById('report-date-display');
            const reportClassInfo = document.getElementById('report-class-info');
            const reportContent = document.getElementById('report-content');
            
            if (reportDateDisplay) reportDateDisplay.textContent = `Date: ${date}`;
            if (reportClassInfo) reportClassInfo.textContent = `Year ${year} - Section ${section}`;
            
            if (result.hasRecord) {
                const record = result.attendanceData;
                if (reportContent) {
                    reportContent.innerHTML = `
                        <div class="report-stats">
                            <div class="stat-row">
                                <span>Total Registered Students:</span>
                                <span>${result.allStudents.length}</span>
                            </div>
                            <div class="stat-row">
                                <span>Present Students:</span>
                                <span style="color: #00ff88">${record.presentStudents.length}</span>
                            </div>
                            <div class="stat-row">
                                <span>Absent Students:</span>
                                <span style="color: #ff4444">${record.absentStudents.length}</span>
                            </div>
                            <div class="stat-row">
                                <span>Attendance Percentage:</span>
                                <span>${((record.presentStudents.length / record.totalStudents) * 100).toFixed(1)}%</span>
                            </div>
                            <div class="stat-row">
                                <span>Faces Detected:</span>
                                <span style="color: #00d4ff">${record.detectedFaces || 0}</span>
                            </div>
                        </div>
                        
                        <div class="report-lists">
                            <div class="report-section">
                                <h4 style="color: #00ff88; margin-bottom: 10px;">Present Students (${record.presentStudents.length})</h4>
                                <ul class="report-student-list">
                                    ${record.presentStudents.map(student => 
                                        `<li>${student.name} (${student.rollNumber})</li>`
                                    ).join('')}
                                </ul>
                            </div>
                            
                            <div class="report-section">
                                <h4 style="color: #ff4444; margin-bottom: 10px;">Absent Students (${record.absentStudents.length})</h4>
                                <ul class="report-student-list">
                                    ${record.absentStudents.map(student => 
                                        `<li>${student.name} (${student.rollNumber})</li>`
                                    ).join('')}
                                </ul>
                            </div>
                        </div>
                    `;
                }
            } else {
                if (reportContent) {
                    const availableDates = result.availableDates || [];
                    reportContent.innerHTML = `
                        <div class="no-record">
                            <p>${result.message || 'No attendance record found for this date and class.'}</p>
                            ${availableDates.length > 0 ? `
                                <div class="available-dates">
                                    <h4>Available Attendance Records:</h4>
                                    <ul>
                                        ${availableDates.map(dateInfo => 
                                            `<li>${dateInfo.date} - ${dateInfo.presentCount}/${dateInfo.totalCount} present</li>`
                                        ).join('')}
                                    </ul>
                                </div>
                            ` : ''}
                            <div class="report-stats">
                                <div class="stat-row">
                                    <span>Total Registered Students:</span>
                                    <span>${result.allStudents.length}</span>
                                </div>
                            </div>
                            <div class="report-section">
                                <h4>All Registered Students</h4>
                                <ul class="report-student-list">
                                    ${result.allStudents.map(student => 
                                        `<li>${student.name} (${student.rollNumber})</li>`
                                    ).join('')}
                                </ul>
                            </div>
                        </div>
                    `;
                }
            }
            
            const reportResults = document.getElementById('report-results');
            if (reportResults) reportResults.style.display = 'block';
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        alert('Network error: ' + error.message);
    }
}

async function viewAllStudents() {
    const year = document.getElementById('report-year').value;
    const section = document.getElementById('report-section').value;
    
    if (!year || !section) {
        alert('Please select year and section.');
        return;
    }
    
    // Hide report results
    document.getElementById('report-results').style.display = 'none';
    
    try {
        const response = await fetch(`${API_BASE_URL}/get-students?year=${year}&section=${section}`);
        const result = await response.json();
        
        if (result.success) {
            document.getElementById('students-class-info').textContent = `Year ${year} - Section ${section}`;
            
            const studentsContent = document.getElementById('students-content');
            
            if (result.students.length > 0) {
                studentsContent.innerHTML = `
                    <div class="report-stats">
                        <div class="stat-row">
                            <span>Total Registered Students:</span>
                            <span>${result.students.length}</span>
                        </div>
                    </div>
                    
                    <div class="report-section">
                        <h4 style="color: #00d4ff; margin-bottom: 15px;">All Students</h4>
                        <div class="students-grid">
                            ${result.students.map((student, index) => `
                                <div class="student-card" data-student-id="${student.id}">
                                    <div class="student-number">${index + 1}</div>
                                    <div class="student-info">
                                        <div class="student-name">${student.name}</div>
                                        <div class="student-roll">Roll: ${student.rollNumber}</div>
                                        <div class="student-phone">Phone: ${student.phoneNumber}</div>
                                    </div>
                                    <button class="delete-student-btn" onclick="deleteStudent('${student.id}', '${student.name}')" title="Delete Student">
                                        <i class="fas fa-trash"></i>
                                    </button>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                `;
            } else {
                studentsContent.innerHTML = `
                    <div class="no-record">
                        <p>No registered students found for Year ${year} - Section ${section}</p>
                    </div>
                `;
            }
            
            document.getElementById('all-students-results').style.display = 'block';
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        alert('Network error: ' + error.message);
    }
}

// Add some additional CSS for report styling
const reportStyles = `
<style>
.report-stats {
    background: linear-gradient(145deg, #0f0f0f, #1a1a1a);
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 20px;
}

.stat-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid #333;
}

.stat-row:last-child {
    border-bottom: none;
}

.report-lists {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
}

.report-section {
    background: linear-gradient(145deg, #0f0f0f, #1a1a1a);
    border-radius: 10px;
    padding: 15px;
}

.report-student-list {
    list-style: none;
    max-height: 200px;
    overflow-y: auto;
}

.report-student-list li {
    padding: 8px;
    margin-bottom: 5px;
    background: linear-gradient(145deg, #1a1a1a, #2a2a2a);
    border-radius: 5px;
    font-size: 14px;
}

.no-record {
    text-align: center;
    color: #cccccc;
    margin-bottom: 20px;
}

@media (max-width: 480px) {
    .report-lists {
        grid-template-columns: 1fr;
    }
}
</style>
`;

// Notification system
function showNotification(message, type = 'info', duration = 3000) {
    const notification = document.getElementById('notification');
    const icon = notification.querySelector('.notification-icon');
    const messageEl = notification.querySelector('.notification-message');
    
    // Set icon based on type
    const icons = {
        success: 'fas fa-check-circle',
        error: 'fas fa-exclamation-circle',
        warning: 'fas fa-exclamation-triangle',
        info: 'fas fa-info-circle'
    };
    
    icon.className = icons[type] || icons.info;
    messageEl.textContent = message;
    
    // Remove existing type classes and add new one
    notification.className = `notification ${type}`;
    
    // Show notification
    setTimeout(() => notification.classList.add('show'), 100);
    
    // Hide notification after duration
    setTimeout(() => {
        notification.classList.remove('show');
    }, duration);
}

// Custom confirm dialog
function showConfirm(message, confirmText = 'Yes') {
    return new Promise((resolve) => {
        const confirmDiv = document.createElement('div');
        confirmDiv.className = 'custom-confirm';
        confirmDiv.innerHTML = `
            <div class="confirm-overlay"></div>
            <div class="confirm-dialog">
                <div class="confirm-content">
                    <i class="fas fa-exclamation-triangle confirm-icon"></i>
                    <p class="confirm-message">${message.replace(/\n/g, '<br>')}</p>
                    <div class="confirm-buttons">
                        <button class="confirm-btn cancel-btn">Cancel</button>
                        <button class="confirm-btn confirm-btn-yes">${confirmText}</button>
                    </div>
                </div>
            </div>
        `;
        
        document.body.appendChild(confirmDiv);
        
        const cancelBtn = confirmDiv.querySelector('.cancel-btn');
        const confirmBtn = confirmDiv.querySelector('.confirm-btn-yes');
        
        cancelBtn.onclick = () => {
            document.body.removeChild(confirmDiv);
            resolve(false);
        };
        
        confirmBtn.onclick = () => {
            document.body.removeChild(confirmDiv);
            resolve(true);
        };
        
        // Close on overlay click
        confirmDiv.querySelector('.confirm-overlay').onclick = () => {
            document.body.removeChild(confirmDiv);
            resolve(false);
        };
    });
}

// Replace all alert() calls with notifications
const originalAlert = window.alert;

window.alert = function(message) {
    if (message.includes('success') || message.includes('Success')) {
        showNotification(message, 'success');
    } else if (message.includes('Error') || message.includes('error')) {
        showNotification(message, 'error');
    } else if (message.includes('WARNING') || message.includes('warning')) {
        showNotification(message, 'warning');
    } else {
        showNotification(message, 'info');
    }
};

// Delete student function
async function deleteStudent(studentId, studentName) {
    const confirmed = await showConfirm(
        `Are you sure you want to delete ${studentName}?\n\nThis will permanently remove:\n• Student details\n• All photos\n• Face recognition data\n\nThis action cannot be undone.`,
        'Yes, Delete'
    );
    
    if (!confirmed) return;
    
    try {
        const response = await fetch(`${API_BASE_URL}/delete-student/${studentId}`, {
            method: 'DELETE'
        });
        
        const result = await response.json();
        
        if (result.success) {
            showNotification(`${studentName} deleted successfully`, 'success');
            
            // Remove student card from UI
            const studentCard = document.querySelector(`[data-student-id="${studentId}"]`);
            if (studentCard) {
                studentCard.style.animation = 'fadeOut 0.3s ease-out';
                setTimeout(() => {
                    studentCard.remove();
                    // Refresh the view
                    viewAllStudents();
                }, 300);
            }
        } else {
            showNotification('Error: ' + result.error, 'error');
        }
    } catch (error) {
        showNotification('Network error: ' + error.message, 'error');
    }
}

// Delete student function
async function deleteStudent(studentId, studentName) {
    const confirmed = await showConfirm(
        `Are you sure you want to delete ${studentName}?\n\nThis will permanently remove:\n• Student details\n• All photos\n• Face recognition data\n\nThis action cannot be undone.`,
        'Yes, Delete'
    );
    
    if (!confirmed) return;
    
    try {
        const response = await fetch(`${API_BASE_URL}/delete-student/${studentId}`, {
            method: 'DELETE'
        });
        
        const result = await response.json();
        
        if (result.success) {
            showNotification(`${studentName} deleted successfully`, 'success');
            
            // Remove student card from UI
            const studentCard = document.querySelector(`[data-student-id="${studentId}"]`);
            if (studentCard) {
                studentCard.style.animation = 'fadeOut 0.3s ease-out';
                setTimeout(() => {
                    studentCard.remove();
                    // Refresh the view
                    viewAllStudents();
                }, 300);
            }
        } else {
            showNotification('Error: ' + result.error, 'error');
        }
    } catch (error) {
        showNotification('Network error: ' + error.message, 'error');
    }
}

// Inject additional styles
document.head.insertAdjacentHTML('beforeend', reportStyles);