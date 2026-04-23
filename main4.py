import cv2
import mediapipe as mp
import random
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands()
cap = cv2.VideoCapture(0)

score = 0
ball_x = random.randint(100, 500)
ball_y = 0
ball_speed = 10

start_time = time.time()
game_duration = 30  # 30 seconds game

game_over = False

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    h, w, c = img.shape

    current_time = time.time()
    elapsed_time = int(current_time - start_time)

    if elapsed_time >= game_duration:
        game_over = True

    if not game_over:
        # Falling ball
        cv2.circle(img, (ball_x, ball_y), 20, (255, 0, 0), -1)
        ball_y += ball_speed

        if ball_y > h:
            ball_y = 0
            ball_x = random.randint(50, w - 50)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                x = int(hand_landmarks.landmark[8].x * w)
                y = int(hand_landmarks.landmark[8].y * h)

                cv2.circle(img, (x, y), 20, (0, 0, 255), -1)

                # Collision
                if abs(x - ball_x) < 30 and abs(y - ball_y) < 30:
                    score += 1
                    ball_speed += 1  # increase difficulty
                    ball_y = 0
                    ball_x = random.randint(50, w - 50)

        cv2.putText(img, f'Score: {score}', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        cv2.putText(img, f'Time: {game_duration - elapsed_time}', (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

    else:
        cv2.putText(img, "GAME OVER", (150, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        cv2.putText(img, f'Final Score: {score}', (150, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 4)

    cv2.imshow("Hand Catch Game", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()