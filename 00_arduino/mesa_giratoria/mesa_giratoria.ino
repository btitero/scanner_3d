/*
  firmware_mesa.ino - TCC Scanner 3D: ESP32 + TMC2209 + NEMA 17 + laser de linha
  Pinagem e velocidade iguais ao teste de bancada que funcionou (AccelStepper).

  Recebe comandos pela USB (115200 baud), um por linha:
    ?          -> PRONTO ...              (teste de comunicacao)
    L1 / L0    -> acende / apaga o laser
    G <graus>  -> gira a mesa <graus> (aceita negativo e decimal). Responde quando PAROU:
                  OK G <angulo acumulado da mesa>
    A          -> OK A <angulo acumulado>
    Z          -> zera o angulo acumulado
    M1 / M0    -> liga / desliga o motor (M0 deixa a mesa solta)
  Feche o Monitor Serial antes de rodar o escanear.py.
*/

#include <AccelStepper.h>

// ---------------- PINAGEM (a do seu teste de bancada) ----------------
#define STEP_PIN     18
#define DIR_PIN      19
#define EN_PIN       21      // LOW = motor ligado (TMC2209)
#define LED_PIN      23      // aceso enquanto a mesa gira
#define PINO_LASER   25      // LOW = laser ACESO, HIGH = APAGADO

// ---------------- MOTOR ----------------
#define PASSOS_MOTOR   200
#define MICROSTEP      8
const float RELACAO = 1.0;                     // voltas do motor por volta da mesa (direto = 1)
const float PASSOS_POR_GRAU = PASSOS_MOTOR * MICROSTEP * RELACAO / 360.0;   // 4,444 passos/grau

// Velocidade e aceleracao do seu teste (em passos). Pode diminuir se quiser mais suave.
const float VELOCIDADE_PASSOS_S = 60.0;
const float ACELERACAO_PASSOS_S2 = 20.0;
const bool  INVERTER_SENTIDO = false;          // troque se quiser o giro para o outro lado

AccelStepper stepper(AccelStepper::DRIVER, STEP_PIN, DIR_PIN);
double alvoGraus = 0.0;      // angulo pedido acumulado (evita somar erro de arredondamento)
String linha;

void laser(bool aceso) { digitalWrite(PINO_LASER, aceso ? LOW : HIGH); }
void motor(bool ligado) { digitalWrite(EN_PIN, ligado ? LOW : HIGH); }
float anguloAtual() { return stepper.currentPosition() / PASSOS_POR_GRAU; }

void executa(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;
  char c = toupper(cmd.charAt(0));
  if (c == '?') {
    Serial.printf("PRONTO scanner-mesa v2 passos_por_grau=%.4f\n", PASSOS_POR_GRAU);
  } else if (c == 'L') {
    bool on = cmd.length() > 1 && cmd.charAt(1) == '1';
    laser(on);
    Serial.println(on ? "OK L1" : "OK L0");
  } else if (c == 'M') {
    bool on = cmd.length() > 1 && cmd.charAt(1) == '1';
    motor(on);
    Serial.println(on ? "OK M1" : "OK M0");
  } else if (c == 'G') {
    float graus = cmd.substring(1).toFloat();
    motor(true);
    alvoGraus += graus;
    long alvo = lround(alvoGraus * PASSOS_POR_GRAU);
    digitalWrite(LED_PIN, HIGH);
    stepper.moveTo(alvo);
    stepper.runToPosition();                  // so responde depois que a mesa parou
    digitalWrite(LED_PIN, LOW);
    Serial.printf("OK G %.4f\n", anguloAtual());
  } else if (c == 'A') {
    Serial.printf("OK A %.4f\n", anguloAtual());
  } else if (c == 'Z') {
    stepper.setCurrentPosition(0);
    alvoGraus = 0.0;
    Serial.println("OK Z");
  } else {
    Serial.println("ERRO comando desconhecido: " + cmd);
  }
}

void setup() {
  pinMode(EN_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  pinMode(PINO_LASER, OUTPUT);
  laser(false);                                // comeca com o laser apagado
  digitalWrite(LED_PIN, LOW);
  motor(true);
  stepper.setPinsInverted(INVERTER_SENTIDO, false, false);
  stepper.setMaxSpeed(VELOCIDADE_PASSOS_S);
  stepper.setAcceleration(ACELERACAO_PASSOS_S2);
  stepper.setCurrentPosition(0);
  Serial.begin(115200);
  delay(300);
  Serial.printf("PRONTO scanner-mesa v2 passos_por_grau=%.4f\n", PASSOS_POR_GRAU);
}

void loop() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (linha.length()) executa(linha);
      linha = "";
    } else if (linha.length() < 64) {
      linha += ch;
    }
  }
}
