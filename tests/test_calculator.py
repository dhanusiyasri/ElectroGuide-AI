import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pytest
from calculator import calculate, from_question

@pytest.mark.parametrize('name,values,expected',[
 ('current',{'V':'12 V','R':'4 ohm'},3),
 ('voltage',{'I':'2 mA','R':'4 kΩ'},8),
 ('resistance',{'V':'12 V','I':'3 A'},4),
 ('power',{'V':'12 V','I':'3 A'},36),
 ('resistor_power',{'V':'12 V','R':'4 ohm'},36),
 ('series',{'R1':'1 kΩ','R2':'2 kΩ'},3000),
 ('parallel',{'R1':'3 kΩ','R2':'6 kΩ'},2000),
 ('divider',{'V':'12 V','R1':'2 kΩ','R2':'4 kΩ'},8),
 ('loaded_divider',{'V':'12 V','R1':'2 kΩ','R2':'4 kΩ','RL':'4 kΩ'},6),
 ('rc',{'R':'10 kiloohm','C':'100 microfarad'},1),
 ('charge_voltage',{'V':'5 V','R':'10 kΩ','C':'100 uF','t':'2 s'},4.3233235838),
 ('discharge_voltage',{'V':'5 V','R':'10 kΩ','C':'100 uF','t':'2 s'},0.6766764162),
 ('charge',{'C':'100 uF','V':'5 V'},0.0005),
 ('energy',{'C':'100 uF','V':'5 V'},0.00125),
 ('rl',{'L':'2 H','R':'4 ohm'},0.5),
 ('kcl',{'Iin':'9 mA','I1':'2 mA','I2':'3 mA'},0.004),
 ('kvl',{'Vsource':'15 V','V1':'4 V','V2':'6 V'},5),
 ('led',{'Vs':'5 V','Vf':'2 V','I':'10 mA'},300),
 ('bjt',{'beta':'100','Ib':'20 uA'},0.002),
])
def test_formula(name,values,expected):
    result=calculate(name,values)
    assert result['result']==pytest.approx(expected)
    assert result['calculation_verified'] and result['sources']

def test_invalid():
    with pytest.raises(ValueError): calculate('current',{'V':'12 V','R':'0 ohm'})

def test_query():
    assert from_question('Calculate current through a 4 ohm resistor connected to a 12 V battery')['result']==3
    assert from_question('Calculate the time constant of an RC circuit with a 10 kiloohm resistor and a 100 microfarad capacitor')['result']==1
    assert from_question('How to develop an Android application?') is None
    assert from_question('Calculate current in two parallel resistors') is None
