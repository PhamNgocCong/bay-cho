# analysis.py
# -----------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


######################
# ANALYSIS QUESTIONS #
######################

# Set the given parameters to obtain the specified policies through
# value iteration.

def question2():
    # Chỉ thay đổi noise từ 0.2 về 0.0 (giữ nguyên discount = 0.9):
    # Khi không có xác suất trượt sang vách cầu (-100), agent sẽ dám đi qua cầu đến +10.
    answerDiscount = 0.9
    answerNoise = 0.0
    return answerDiscount, answerNoise

def question3a():
    # Chọn lối ra gần (+1), chấp nhận rủi ro đi sát vách đá (-10):
    # discount nhỏ khiến +10 ở xa bị chiết khấu mạnh hơn +1; noise = 0 loại bỏ rủi ro trượt xuống vực.
    answerDiscount = 0.2
    answerNoise = 0.0
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3b():
    # Chọn lối ra gần (+1), tránh vách đá (-10):
    # discount nhỏ ưu tiên +1; noise = 0.2 tạo rủi ro trượt xuống -10 khiến agent đi vòng đường trên an toàn.
    answerDiscount = 0.3
    answerNoise = 0.2
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3c():
    # Chọn lối ra xa (+10), chấp nhận rủi ro đi sát vách đá (-10):
    # discount cao giữ giá trị +10 lớn hơn +1; noise = 0 giúp agent đi đường ngắn nhất sát vách đá.
    answerDiscount = 0.9
    answerNoise = 0.0
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3d():
    # Chọn lối ra xa (+10), tránh vách đá (-10):
    # discount cao ưu tiên +10; noise = 0.2 buộc agent đi vòng phía trên tránh rơi xuống -10.
    answerDiscount = 0.9
    answerNoise = 0.2
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3e():
    # Tránh cả 2 lối ra lẫn vách đá (không bao giờ kết thúc):
    # livingReward dương lớn (10.0) khiến tổng thưởng khi ở lại mãi mãi lớn hơn mọi lối ra kết thúc.
    answerDiscount = 0.9
    answerNoise = 0.0
    answerLivingReward = 10.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question7():
    # Với Q-Learning chỉ chạy 50 episodes trên bridgeGrid, không tồn tại cặp (epsilon, alpha) nào
    # đảm bảo hội tụ tìm ra chính sách tối ưu vượt cầu với xác suất > 99%.
    return 'NOT POSSIBLE'

if __name__ == '__main__':
    print('Answers to analysis questions:')
    import analysis
    for q in [q for q in dir(analysis) if q.startswith('question')]:
        response = getattr(analysis, q)()
        print('  Question %s:\t%s' % (q, str(response)))
