# Data Dictionary (`data/student_performance.csv`)

- **Rows**: 649 students
- **Target**: `at_risk = 1 - Pass_Flag` (1 if `G3 < 10`, i.e., At-Risk/Fail; 0 if `G3 >= 10`, On-Track/Pass).
- **Leakage columns excluded from model features**: `G3`, `Pass_Fail`, `Pass_Flag`, `Risk_Tier`, `at_risk`.

## Base & Engineered Features

- **Demographics & Family**: `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `guardian`, `Age_Group`, `Parent_Edu_Avg`
- **Academic & Support**: `traveltime`, `studytime`, `failures`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`, `Previous_Failure_Flag`, `Support_Count`, `Internet_Flag`
- **Behavior & Attendance**: `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`, `Total_Alcohol`, `Absence_Level`
- **Early Period Grades**: `G1`, `G2`, `Grade_Trajectory` (`G2 - G1`)
