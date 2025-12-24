import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt


room_temp = ctrl.Antecedent(np.arange(10, 41, 1), 'room_temp')

delta_temp = ctrl.Antecedent(np.arange(-5, 6, 1), 'delta_temp')


ac_control = ctrl.Consequent(np.arange(-90, 91, 1), 'ac_control')


room_temp['very_cold'] = fuzz.trimf(room_temp.universe, [10, 10, 16])
room_temp['cold'] = fuzz.trimf(room_temp.universe, [14, 18, 22])
room_temp['norm'] = fuzz.trimf(room_temp.universe, [20, 24, 28])
room_temp['warm'] = fuzz.trimf(room_temp.universe, [26, 30, 34])
room_temp['very_warm'] = fuzz.trimf(room_temp.universe, [32, 40, 40])


delta_temp['neg'] = fuzz.trimf(delta_temp.universe, [-5, -5, 0])
delta_temp['zero'] = fuzz.trimf(delta_temp.universe, [-1, 0, 1])
delta_temp['pos'] = fuzz.trimf(delta_temp.universe, [0, 5, 5])


ac_control['cool_big'] = fuzz.trimf(ac_control.universe, [-90, -90, -45])
ac_control['cool_small'] = fuzz.trimf(ac_control.universe, [-60, -30, 0])
ac_control['off'] = fuzz.trimf(ac_control.universe, [-10, 0, 10])
ac_control['heat_small'] = fuzz.trimf(ac_control.universe, [0, 30, 60])
ac_control['heat_big'] = fuzz.trimf(ac_control.universe, [45, 90, 90])


r1 = ctrl.Rule(room_temp['very_warm'] & delta_temp['pos'], ac_control['cool_big'])
r2 = ctrl.Rule(room_temp['very_warm'] & delta_temp['neg'], ac_control['cool_small'])
r3 = ctrl.Rule(room_temp['warm'] & delta_temp['pos'], ac_control['cool_big'])
r4 = ctrl.Rule(room_temp['warm'] & delta_temp['neg'], ac_control['off']) # Вимкнути

r5 = ctrl.Rule(room_temp['very_cold'] & delta_temp['neg'], ac_control['heat_big'])
r6 = ctrl.Rule(room_temp['very_cold'] & delta_temp['pos'], ac_control['heat_small'])
r7 = ctrl.Rule(room_temp['cold'] & delta_temp['neg'], ac_control['heat_big'])
r8 = ctrl.Rule(room_temp['cold'] & delta_temp['pos'], ac_control['off']) # Вимкнути

r9 = ctrl.Rule(room_temp['very_warm'] & delta_temp['zero'], ac_control['cool_big'])
r10 = ctrl.Rule(room_temp['warm'] & delta_temp['zero'], ac_control['cool_small'])
r11 = ctrl.Rule(room_temp['very_cold'] & delta_temp['zero'], ac_control['heat_big'])
r12 = ctrl.Rule(room_temp['cold'] & delta_temp['zero'], ac_control['heat_small'])

r13 = ctrl.Rule(room_temp['norm'] & delta_temp['pos'], ac_control['cool_small'])
r14 = ctrl.Rule(room_temp['norm'] & delta_temp['neg'], ac_control['heat_small'])
r15 = ctrl.Rule(room_temp['norm'] & delta_temp['zero'], ac_control['off'])

ac_system = ctrl.ControlSystem([r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15])
ac_sim = ctrl.ControlSystemSimulation(ac_system)


t_range = np.arange(10, 40, 1)
d_range = np.arange(-5, 5, 0.5)
x, y = np.meshgrid(t_range, d_range)
z = np.zeros_like(x)

for i in range(d_range.size):
    for j in range(t_range.size):
        ac_sim.input['room_temp'] = x[i, j]
        ac_sim.input['delta_temp'] = y[i, j]
        try:
            ac_sim.compute()
            z[i, j] = ac_sim.output['ac_control']
        except:
            z[i, j] = 0

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(x, y, z, cmap='coolwarm')
ax.set_xlabel('Т-ра кімнати')
ax.set_ylabel('Швидкість зміни')
ax.set_zlabel('Дія кондиціонера')
plt.title('Поверхня керування кондиціонером (Task 2)')
plt.savefig('Task2_Surface.png')
plt.show()

print("--- Результат Завдання 2 ---")
print("Графік поверхні згенеровано.")
