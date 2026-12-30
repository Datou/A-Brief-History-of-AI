"""Only the three recorded sensor streams are needed on novel clips."""
import sys
import geometry640_sensors as sensors
from prior_split import BASE, TEST, FRAMES

if __name__=='__main__':
    sensors.CASES={name:FRAMES for name in TEST}
    sensors.LOGS=BASE/'logs'
    sys.argv=[sys.argv[0],'--work',str(BASE/'cache')]
    sensors.main()
