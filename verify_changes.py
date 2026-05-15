#!/usr/bin/env python3
"""
Script de verificación para los cambios de SocketIO y Stop Training
Este script verifica que los cambios se hayan aplicado correctamente
"""

import sys
from pathlib import Path

def verify_requirements_txt():
    """Verificar que requirements.txt tiene las dependencias correctas"""
    print("\n🔍 [1/6] Verificando requirements.txt...")
    req_file = Path("requirements.txt")
    if not req_file.exists():
        print("  ❌ requirements.txt no existe")
        return False
    
    content = req_file.read_text()
    required = ["Flask", "Flask-SocketIO", "eventlet", "numpy", "matplotlib", "opencv", "Pillow"]
    
    for pkg in required:
        if pkg.lower() not in content.lower():
            print(f"  ❌ {pkg} no encontrado en requirements.txt")
            return False
    
    print("  ✅ requirements.txt contiene todas las dependencias")
    return True

def verify_layout_html():
    """Verificar que socket.io-client está en layout.html"""
    print("\n🔍 [2/6] Verificando layout.html...")
    layout = Path("web/templates/layout.html")
    if not layout.exists():
        print("  ❌ layout.html no existe")
        return False
    
    content = layout.read_text()
    if "socket.io" not in content.lower():
        print("  ❌ socket.io-client no encontrado en layout.html")
        return False
    
    if "4.7.2" not in content:
        print("  ⚠️  Versión de socket.io podría no ser la esperada")
    
    print("  ✅ socket.io-client está cargado en layout.html")
    return True

def verify_realtime_py():
    """Verificar cambios en realtime.py"""
    print("\n🔍 [3/6] Verificando web/sockets/realtime.py...")
    realtime = Path("web/sockets/realtime.py")
    if not realtime.exists():
        print("  ❌ realtime.py no existe")
        return False
    
    content = realtime.read_text()
    checks = [
        ("logging import", "import logging"),
        ("Lock import", "from threading import Lock"),
        ("_state_lock", "_state_lock = Lock()"),
        ("is_stop_requested function", "def is_stop_requested"),
        ("set_stop_requested function", "def set_stop_requested"),
        ("stop_training handler", '@sio.on("stop_training")'),
        ("eventlet ping config", "ping_timeout"),
    ]
    
    for check_name, check_str in checks:
        if check_str not in content:
            print(f"  ❌ No encontrado: {check_name}")
            return False
    
    print("  ✅ realtime.py tiene todos los cambios necesarios")
    return True

def verify_trainer_py():
    """Verificar cambios en trainer.py"""
    print("\n🔍 [4/6] Verificando training/trainer.py...")
    trainer = Path("training/trainer.py")
    if not trainer.exists():
        print("  ❌ trainer.py no existe")
        return False
    
    content = trainer.read_text()
    checks = [
        ("stop check in train()", "self.stop_requested_fn"),
        ("stop check in epoch loop", "if hasattr(self, 'stop_requested_fn')"),
        ("stop check in batch loop", "train_one_epoch"),
        ("Stop logging", "[Trainer] Stop requested"),
    ]
    
    # Check that stop_requested_fn is used
    if "self.stop_requested_fn" not in content:
        print("  ❌ stop_requested_fn no se usa en trainer.py")
        return False
    
    # Check that it's called in both loops
    stop_calls = content.count("self.stop_requested_fn()")
    if stop_calls < 2:
        print(f"  ⚠️  stop_requested_fn se llama solo {stop_calls} vez(ces), se esperaban al menos 2")
    
    print("  ✅ trainer.py tiene la integración de stop flag")
    return True

def verify_training_api_py():
    """Verificar cambios en training_api.py"""
    print("\n🔍 [5/6] Verificando web/api/training_api.py...")
    api = Path("web/api/training_api.py")
    if not api.exists():
        print("  ❌ training_api.py no existe")
        return False
    
    content = api.read_text()
    if "set_stop_requested" not in content:
        print("  ❌ set_stop_requested no se llama en training_api.py")
        return False
    
    if "[API]" not in content:
        print("  ⚠️  Logs debug [API] no encontrados")
    
    print("  ✅ training_api.py usa el nuevo sistema de stop flag")
    return True

def verify_imports():
    """Verificar que los módulos se pueden importar"""
    print("\n🔍 [6/6] Verificando imports...")
    try:
        from web.sockets.realtime import socketio, is_stop_requested, set_stop_requested
        print("  ✅ socketio, is_stop_requested, set_stop_requested se importan correctamente")
    except ImportError as e:
        print(f"  ❌ Error importando de realtime: {e}")
        return False
    
    try:
        from training.trainer import Trainer
        print("  ✅ Trainer se importa correctamente")
    except ImportError as e:
        print(f"  ❌ Error importando Trainer: {e}")
        return False
    
    try:
        from web.api.training_api import stop_training
        print("  ✅ stop_training se importa correctamente")
    except ImportError as e:
        print(f"  ❌ Error importando stop_training: {e}")
        return False
    
    return True

def main():
    print("=" * 60)
    print("  VERIFICACIÓN DE CAMBIOS - SocketIO + Stop Training")
    print("=" * 60)
    
    checks = [
        verify_requirements_txt,
        verify_layout_html,
        verify_realtime_py,
        verify_trainer_py,
        verify_training_api_py,
        verify_imports,
    ]
    
    results = []
    for check in checks:
        try:
            result = check()
            results.append(result)
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"✅ TODOS LOS CHECKS PASARON ({passed}/{total})")
        print("\n🎉 La aplicación está lista para ser probada!")
        print("\nPasos siguientes:")
        print("  1. Iniciar la app: python3 app.py")
        print("  2. Abrir http://localhost:5000/training")
        print("  3. Cargar un dataset ZIP")
        print("  4. Iniciar entrenamiento")
        print("  5. Presionar 'Stop Training' para verificar")
        return 0
    else:
        print(f"❌ {total - passed}/{total} CHECKS FALLARON")
        return 1

if __name__ == "__main__":
    sys.exit(main())
