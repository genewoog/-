import sys
import math
import cv2
import mediapipe as mp
import keyboard
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QPen, QColor, QBrush
from PyQt5.QtWidgets import QApplication, QWidget

class GestureSmartOverlay(QWidget):
    def __init__(self):
        super().__init__()
        
        self.setWindowFlags(
            Qt.FramelessWindowHint | 
            Qt.WindowStaysOnTopHint | 
            Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.showFullScreen()
        
        screen = QApplication.primaryScreen().size()
        self.screen_w = screen.width()
        self.screen_h = screen.height()
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        self.cap = cv2.VideoCapture(0)
        
        self.strokes = []
        self.current_stroke = []
        self.prev_x, self.prev_y = None, None
        
        self.curr_x, self.curr_y = None, None
        
        self.smooth_x, self.smooth_y = None, None
        self.smooth_factor = 0.25  
        
        self.current_mode = "IDLE"
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_drawing)
        self.timer.start(16)
        
        print("\n=== [제스처 기반 에어 드로잉 & 수정된 제스처 모드] ===")
        print("🔴 검지만 펴고 나머지 접기: 빨간색 펜촉 + 선 그리기 (그리기 모드)")
        print("🟢 검지와 중지 펴고 약지·새끼 접기: 초록색 펜촉 + 펜 떼기 (이동 모드)")
        print("🔵 손바닥 다 펴기: 파란색 펜촉 + 획 지우기 (지우개 모드)")
        print("🗑️ 전체 초기화: [C] 키 | 종료: [ESC]\n")

    def update_drawing(self):
        if keyboard.is_pressed('esc'):
            self.close_app()
            return
        if keyboard.is_pressed('c') or keyboard.is_pressed('C'):
            self.strokes.clear()
            self.current_stroke.clear()
            self.prev_x, self.prev_y = None, None
            self.smooth_x, self.smooth_y = None, None
            print("🗑️ 모든 캔버스가 초기화되었습니다.")

        success, frame = self.cap.read()
        if not success:
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb_frame)

        raw_x, raw_y = None, None
        is_drawing_mode = False
        is_eraser_mode = False
        is_pen_up_mode = False

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                lm = hand_landmarks.landmark
                
                index_tip = lm[8]
                raw_x = int(index_tip.x * self.screen_w)
                raw_y = int(index_tip.y * self.screen_h)

                # 각 손가락 접힘 판정 (팁이 PIP 관절보다 아래에 있으면 접힌 것으로 판단)
                index_folded = lm[8].y > lm[6].y
                middle_folded = lm[12].y > lm[10].y
                ring_folded = lm[16].y > lm[14].y
                pinky_folded = lm[20].y > lm[18].y

                # 요청하신 제스처 매핑 적용
                if not index_folded and not middle_folded and not ring_folded and not pinky_folded:
                    is_eraser_mode = True  # 손바닥을 다 펴면 지우개
                elif not index_folded and not middle_folded and ring_folded and pinky_folded:
                    is_pen_up_mode = True  # 검지, 중지 피고 약지, 새끼 접기 (펜 떼기)
                elif not index_folded and middle_folded and ring_folded and pinky_folded:
                    is_drawing_mode = True  # 검지만 피고 나머지 접기 (그리기)

        if raw_x is not None and raw_y is not None:
            if self.smooth_x is None or self.smooth_y is None:
                self.smooth_x, self.smooth_y = raw_x, raw_y
            else:
                self.smooth_x = self.smooth_x + (raw_x - self.smooth_x) * self.smooth_factor
                self.smooth_y = self.smooth_y + (raw_y - self.smooth_y) * self.smooth_factor
            
            self.curr_x = int(self.smooth_x)
            self.curr_y = int(self.smooth_y)
        else:
            self.curr_x, self.curr_y = None, None

        if is_eraser_mode:
            self.current_mode = "ERASER"
        elif is_pen_up_mode:
            self.current_mode = "IDLE"
        elif is_drawing_mode:
            self.current_mode = "DRAW"
        else:
            self.current_mode = "IDLE"

        # 1. 지우개 모드 처리
        if is_eraser_mode and self.curr_x is not None and self.curr_y is not None:
            self.prev_x, self.prev_y = None, None
            if len(self.current_stroke) > 0:
                self.strokes.append(self.current_stroke)
                self.current_stroke = []
            
            eraser_radius = 20
            remaining_strokes = []
            erased_count = 0
            
            for stroke in self.strokes:
                hit = False
                for x1, y1, x2, y2 in stroke:
                    if self.dist_point_to_segment(self.curr_x, self.curr_y, x1, y1, x2, y2) <= eraser_radius:
                        hit = True
                        break
                if hit:
                    erased_count += 1
                else:
                    remaining_strokes.append(stroke)
            
            if erased_count > 0:
                self.strokes = remaining_strokes
            self.update()
            return

        # 2. 펜 떼기 모드 또는 일반 상태 처리
        if is_pen_up_mode or not is_drawing_mode:
            if len(self.current_stroke) > 0:
                self.strokes.append(self.current_stroke)
                self.current_stroke = []
            self.prev_x, self.prev_y = None, None
            self.update()
            return

        # 3. 그리기 모드 처리
        if is_drawing_mode and self.curr_x is not None and self.curr_y is not None:
            if self.prev_x is not None and self.prev_y is not None:
                segment = (self.prev_x, self.prev_y, self.curr_x, self.curr_y)
                self.current_stroke.append(segment)
            self.prev_x, self.prev_y = self.curr_x, self.curr_y
            self.update()
            return

    def dist_point_to_segment(self, px, py, x1, y1, x2, y2):
        l2 = (x2 - x1)**2 + (y2 - y1)**2
        if l2 == 0:
            return math.hypot(px - x1, py - y1)
        t = max(0, min(1, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / l2))
        proj_x = x1 + t * (x2 - x1)
        proj_y = y1 + t * (y2 - y1)
        return math.hypot(px - proj_x, py - proj_y)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        
        pen = QPen(QColor(255, 0, 0, 255), 6, Qt.SolidLine)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        
        for stroke in self.strokes:
            for x1, y1, x2, y2 in stroke:
                painter.drawLine(x1, y1, x2, y2)
                
        for x1, y1, x2, y2 in self.current_stroke:
            painter.drawLine(x1, y1, x2, y2)

        if self.curr_x is not None and self.curr_y is not None:
            if self.current_mode == "DRAW":
                cursor_color = QColor(255, 0, 0, 220)
                radius = 8
            elif self.current_mode == "ERASER":
                cursor_color = QColor(0, 100, 255, 220)
                radius = 20
            else:
                cursor_color = QColor(0, 255, 100, 200)
                radius = 6

            painter.setPen(QPen(QColor(255, 255, 255, 255), 2, Qt.SolidLine))
            painter.setBrush(QBrush(cursor_color))
            painter.drawEllipse(self.curr_x - radius, self.curr_y - radius, radius * 2, radius * 2)

    def close_app(self):
        self.cap.release()
        self.close()
        sys.exit()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    overlay = GestureSmartOverlay()
    sys.exit(app.exec_())
