# Воспроизведение

Для чтения таблицы и проверки арифметики достаточно стандартной библиотеки Python. Команда пересобирает summary.csv и reward.svg из CSV пяти запусков.

~~~bash
python analyze.py
~~~

## Среда обучения

Запуски проведены на Windows, Python 3.12, CPU. В отдельном окружении Python установите зависимости. Пакет playground здесь используется только как источник исходных XML сцены. Для обучения через нативный MuJoCo его зависимости JAX не требуются.

~~~bash
python -m pip install -r requirements.txt
python -m pip install --no-deps playground==0.1.0
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git menagerie
git -C menagerie checkout 1b86ece576591213e2b666ebf59508454200ca97 -- franka_emika_panda
~~~

## Проверка сохранённых моделей

~~~bash
python replay.py --panda menagerie/franka_emika_panda
~~~

Скрипт загружает веса каждой политики и заново проводит 10 эпизодов. Он сравнивает итоговое расстояние, успех и сумму наград с episodes.csv. Сообщение о совпадении означает воспроизводимость оценки. На другом оборудовании численные различия в физике могут изменить траектории.

## Повторное обучение

Команды выполняются из корня проекта. Исходные результаты находятся в results. При повторении создаётся отдельный каталог rerun. Если одноимённый каталог уже есть, программа останавливается, чтобы сохранить предыдущий результат.

~~~bash
python cpu.py baseline --panda menagerie/franka_emika_panda
python cpu.py max_iters_500 --panda menagerie/franka_emika_panda
python cpu.py box_target_strong --panda menagerie/franka_emika_panda
python cpu.py qpos_strong --panda menagerie/franka_emika_panda
python cpu.py box_target_weak --panda menagerie/franka_emika_panda
python replay.py --panda menagerie/franka_emika_panda --results rerun
~~~

В конце каждого обучения оценка выполняется автоматически. Для теста на пяти итерациях можно добавить --test. Тестовые результаты попадут в test_runs.

## Связь с исходным проектом

В [конфигурации из практики 1](archive/my_first_run/config.json) сохранены сетевые архитектуры и настройки PPO. Специфичные для опыта значения берутся из configs. Точные значения после подстановки записаны в settings.json и ppo.json. Интервал сохранения равен длине запуска, он не влияет на обучение.

За основу взяты [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground), задача PandaPickCube из версии 0.1.0, и [модель Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/1b86ece576591213e2b666ebf59508454200ca97/franka_emika_panda). В cpu.py реализована адаптация задачи для нативного MuJoCo с NumPy. Отличия от исходного train.py включают движок вместо MJX, генерацию стартов через NumPy, вызов mj_forward при сбросе и две среды вместо 4096. Поэтому численные результаты с GPU-запусками из практики 1 напрямую не сравниваются.

На каждое действие приходится четыре шага физики по 0,005 с. Управление ограничено диапазоном от −1 до 1 и масштабируется на 0,04. Эпизод длится до 150 действий. На оценке используется детерминированная политика. В каждом CSV поле reached означает, что расстояние от захвата до кубика хотя бы раз было меньше 0,012 м. Само по себе это не доказывает подъём.

Компонента box_target включается только после такого сближения. Её вес меняет награду за близость кубика к цели и ориентацию. Компонента robot_target_qpos непрерывно поощряет близость суставов к начальной позе. Другие веса постоянны — gripper_box равен 4, no_floor_collision равен 0,25.

Для повторного получения таблицы измерений добавьте к команде replay.py аргумент --diagnostics diagnostics.csv. В ней приведены минимальное расстояние от захвата до кубика, средняя за эпизод евклидова норма отклонения углов семи суставов от начальных значений и максимальная высота центра кубика.
