import importlib
import pkgutil
from config.logger import setup_logging

TAG = __name__

logger = setup_logging()

def auto_import_modules(package_name):
    """
    自动导入指定包内的所有模块。

    Args:
        package_name (str): 包的名称，如 'functions'。
    """
    # 获取包的路径
    package = importlib.import_module(package_name)
    package_path = package.__path__

    # 遍历包内的所有模块
    for _, module_name, _ in pkgutil.iter_modules(package_path):
        # 导入模块
        full_module_name = f"{package_name}.{module_name}"
        try:
            importlib.import_module(full_module_name)
        except ModuleNotFoundError as exc:
            # Instalação mínima (nó de voz): plugins que trazem SDKs de terceiros
            # pesados ficam de fora em vez de derrubar o arranque.
            logger.bind(tag=TAG).warning(
                f"plugin '{full_module_name}' ignorado: falta a dependência {exc.name}"
            )
        #logger.bind(tag=TAG).info(f"模块 '{full_module_name}' 已加载")