# Visual Servoing Robotics IA

Este projeto implementa um sistema de visual servoing para robótica utilizando ROS 2, YOLO, e técnicas de visão computacional. O código está organizado em pacotes ROS 2, scripts auxiliares e inferência de modelos de detecção de objetos.

## Estrutura dos Pacotes

- **control_pkg**: Controle do robô e execução de comandos de movimento.
- **perception_pkg**: Percepção visual, detecção de objetos (YOLO), homografia e manipulação de imagens.
- **visual_servoing_interfaces**: Definição de mensagens e serviços customizados para integração entre módulos.

## Requisitos de Software

- **ROS 2** (recomendado: Humble ou superior)
- **Python >= 3.8**
- **NVIDIA Driver** e **NVIDIA Container Toolkit** (para uso de GPU)
- **ADB** (Android Debug Bridge, se for utilizar câmeras Android)
  - Versão utilizada:
    - Android Debug Bridge version 1.0.41
    - Version 36.0.2-14143358
    - Installed as /home/luizcsneto/.platform-tools/adb
    - Running on Linux 6.8.0-106-generic (x86_64)
- **Fast DDS** (eProsima Fast RTPS)

### Principais Bibliotecas Python

- `ultralytics` (YOLO)
- `opencv-python`
- `av` (decodificação de vídeo)
- `scrcpy` (streaming de vídeo Android, instale via sistema)

Instale as dependências Python principais:

```bash
pip install ultralytics opencv-python av
```

> ⚠️ **Atenção:** Instalar o scrcpy via `apt install scrcpy` pode instalar uma versão desatualizada ou incompatível. Recomenda-se instalar a versão mais recente diretamente do repositório oficial ou via snap/flatpak.

**Instalação recomendada do scrcpy:**

```bash
# Instale o adb (caso ainda não tenha)
sudo apt install adb
# Instale o scrcpy via snap para garantir versão recente
sudo snap install scrcpy
```

Ou siga as instruções oficiais: https://github.com/Genymobile/scrcpy

## Configuração do Fast DDS (Fast RTPS)

Para evitar o uso de Shared Memory (SHM) e permitir que o controller da imagem do ROS do Denso apareça localmente no seu sistema (e não no Docker), utilize o seguinte arquivo de perfil XML:

Salve como `~/.fastdds_no_shm.xml`:

```xml
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>udp_transport</transport_id>
      <type>UDPv4</type>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="no_shm_profile" is_default_profile="true">
    <rtps>
      <userTransports>
        <transport_id>udp_transport</transport_id>
      </userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
```

Adicione ao seu `~/.bashrc` para carregar automaticamente:

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/.fastdds_no_shm.xml
```

**Observação:**
Esta configuração é especialmente útil caso o controller da imagem do ROS do Denso (em execução em container ou VM) não esteja aparecendo localmente no seu sistema devido a restrições de SHM. Utilize este perfil para forçar o uso de UDP e evitar problemas de comunicação entre o ROS do Denso e o seu ambiente local.

## Observações

- Certifique-se de que o driver NVIDIA e o toolkit para containers estejam corretamente instalados para uso de GPU.
- Para câmeras Android, instale o `adb` (Android Debug Bridge) na versão recomendada acima:
  ```bash
  sudo apt install adb
  ```
- Para streaming de vídeo de dispositivos Android, instale também o `scrcpy`:
  ```bash
  sudo apt install scrcpy
  ```
- Para ROS 2, siga as instruções oficiais: https://docs.ros.org/en/humble/Installation.html

## Execução

Para rodar os nós principais:

```bash
# Ative seu ambiente ROS 2
source /opt/ros/humble/setup.bash
# Ative o workspace local (se aplicável)
source install/setup.bash
# Execute um nó, por exemplo:
ros2 run perception_pkg vision_node
```

Consulte os scripts e pacotes para mais detalhes sobre funcionalidades específicas.

## Pacotes Python utilizados no projeto

Lista dos principais pacotes Python utilizados (veja `pip list` para detalhes completos):

- ultralytics (8.3.250)
- opencv-python (4.12.0.88)
- av (17.0.0)

Consulte o comando `pip list` para a lista completa e versões exatas do seu ambiente.
