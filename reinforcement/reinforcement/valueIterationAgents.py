# valueIterationAgents.py
# -----------------------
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


# valueIterationAgents.py
# -----------------------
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


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        # Cài đặt lặp giá trị theo lô (Batch Value Iteration):
        # Tính toàn bộ V_{k+1} dựa hoàn toàn trên bản sao V_k (self.values), sau đó mới ghi đè.
        for _ in range(self.iterations):
            newValues = util.Counter()
            for state in self.mdp.getStates():
                if self.mdp.isTerminal(state):
                    newValues[state] = 0.0
                else:
                    actions = self.mdp.getPossibleActions(state)
                    if actions:
                        # Phương trình Bellman: V_{k+1}(s) = max_a Q_k(s, a)
                        newValues[state] = max(
                            self.computeQValueFromValues(state, action)
                            for action in actions
                        )
            self.values = newValues


    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]


    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        # Công thức Bellman Q(s, a) = sum_{s'} T(s, a, s') * [R(s, a, s') + gamma * V_k(s')]
        qValue = 0.0
        for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):
            reward = self.mdp.getReward(state, action, nextState)
            qValue += prob * (reward + self.discount * self.values[nextState])
        return qValue

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        # Nếu là trạng thái kết thúc hoặc không có hành động hợp lệ thì trả về None
        if self.mdp.isTerminal(state):
            return None

        actions = self.mdp.getPossibleActions(state)
        if not actions:
            return None

        # Chọn hành động tối ưu pi*(s) = argmax_a Q(s, a)
        bestAction = None
        bestValue = float('-inf')
        for action in actions:
            qVal = self.computeQValueFromValues(state, action)
            if qVal > bestValue:
                bestValue = qVal
                bestAction = action
        return bestAction

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)


class PrioritizedSweepingValueIterationAgent(ValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A PrioritizedSweepingValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs prioritized sweeping value iteration
        for a given number of iterations using the supplied parameters.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100, theta = 1e-5):
        """
          Your prioritized sweeping value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy.
        """
        self.theta = theta
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        # Prioritized Sweeping Value Iteration:
        # Ưu tiên cập nhật trước những trạng thái có sai lệch Bellman |V(s) - max_a Q(s, a)| lớn nhất.
        states = self.mdp.getStates()

        # Bước 1: Tính tập các trạng thái tiền nhiệm (predecessors) cho từng trạng thái
        # p thuộc predecessors[s] nếu tồn tại hành động a có xác suất chuyển T(p, a, s) > 0
        predecessors = {state: set() for state in states}
        for state in states:
            if self.mdp.isTerminal(state):
                continue
            for action in self.mdp.getPossibleActions(state):
                for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):
                    if prob > 0:
                        predecessors[nextState].add(state)

        # Bước 2: Khởi tạo hàng đợi ưu tiên (min-heap) với độ ưu tiên = -diff
        pq = util.PriorityQueue()
        for state in states:
            if self.mdp.isTerminal(state):
                continue
            actions = self.mdp.getPossibleActions(state)
            if not actions:
                continue
            maxQ = max(self.computeQValueFromValues(state, a) for a in actions)
            diff = abs(self.values[state] - maxQ)
            pq.push(state, -diff)

        # Bước 3: Lặp tối đa self.iterations lần, pop trạng thái có sai số lớn nhất để cập nhật
        for _ in range(self.iterations):
            if pq.isEmpty():
                break

            state = pq.pop()
            if not self.mdp.isTerminal(state):
                actions = self.mdp.getPossibleActions(state)
                if actions:
                    self.values[state] = max(
                        self.computeQValueFromValues(state, a) for a in actions
                    )

            # Lan truyền cập nhật ngược về các trạng thái tiền nhiệm nếu sai số vượt ngưỡng theta
            for pred in predecessors[state]:
                if self.mdp.isTerminal(pred):
                    continue
                predActions = self.mdp.getPossibleActions(pred)
                if not predActions:
                    continue
                maxQ = max(self.computeQValueFromValues(pred, a) for a in predActions)
                diff = abs(self.values[pred] - maxQ)
                if diff > self.theta:
                    pq.update(pred, -diff)

