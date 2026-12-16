import logging
import os
import shutil
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from socket import error as socket_error

import serial
from fabric import Connection
from paramiko.ssh_exception import AuthenticationException


@dataclass
class SSHParams:
    hostname: str
    username: str


@dataclass
class SerialParams:
    device_path: Path
    serial_port: str = "/dev/ttyACM0"
    baud_rate: int = 115200


class SSHException(Exception):
    pass


class RemoteCommandError(SSHException):
    """The remote program returned a nonzero exit status after connecting."""


class Host(ABC):
    @abstractmethod
    def __init__(self, params):
        pass

    @abstractmethod
    def put_file(self, local_path: Path, remote_path: str | None) -> str:
        pass

    @abstractmethod
    def run_command(self, command: str) -> str:
        pass


class RPiHost(Host):
    def __init__(self, params: SSHParams):
        self.hostname = params.hostname
        self.username = params.username
        self.logger = logging.getLogger("explorer.platforms.deployment.device_communication.Host")

    def _get_connection(self):
        return Connection(host=self.hostname, user=self.username)

    def run_command(self, command: str) -> str:
        try:
            with self._get_connection() as conn:
                self.logger.info(
                    "Install program on target. Hostname: %s - User: %s",
                    conn.host,
                    conn.user,
                )
                result = conn.run(command, warn=True, hide=True)
        except (socket_error, AuthenticationException) as exc:
            self._raise_authentication_err(exc)

        if result.failed:
            raise RemoteCommandError(
                "The command `{0}` on host {1} failed with the error: {2}".format(
                    command, self.hostname, str(result.stderr)
                )
            )
        return result.stdout

    def put_file(self, local_path: Path, remote_path: str | None) -> str:
        try:
            with self._get_connection() as conn:
                conn.put(local_path, remote_path)
        except (socket_error, AuthenticationException) as exc:
            self._raise_authentication_err(exc)

        return ""

    def _raise_authentication_err(self, exc):
        raise SSHException(
            "SSH: could not connect to {host} (username: {user}): {exc}".format(
                host=self.hostname, user=self.username, exc=exc
            )
        )


class PicoHost(Host):
    def __init__(self, params: SerialParams):
        self.BAUD_RATE = params.baud_rate
        self.host_name = params.device_path
        self.logger = logging.getLogger("explorer.platforms.deployment.device_communication.PicoHost")
        self.serial_port = params.serial_port
        self.timeout_s = 40

    def _get_measurement(self) -> str:
        self._wait_for_pico(self.serial_port)
        line = ""
        try:
            with serial.Serial(self.serial_port, self.BAUD_RATE, timeout=1) as ser:
                line = self._read_serial_once(ser)
        except serial.SerialException as e:
            self.logger.error("Error with serial communication!")
            raise e
        except PermissionError as e:
            self.logger.error(
                "Permission Error with serial communication! Probably you need to add the user to dialout and tty group."
            )
            raise e

        return line

    def put_file(self, local_path: Path, remote_path: str | None) -> str:
        self.logger.info("Wait for pico to deploy...")
        deadline = time.monotonic() + self.timeout_s
        while not os.path.isdir(self.host_name):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Pico BOOTSEL volume {self.host_name} did not appear within {self.timeout_s}s"
                )
            time.sleep(0.5)

        shutil.copyfile(
            local_path,
            Path(self.host_name) / Path(local_path).name,
        )
        return self._get_measurement()

    def _wait_for_pico(self, port):
        self.logger.info("Wait for pico answer on Port " + port + "...")
        deadline = time.monotonic() + self.timeout_s
        while not os.path.exists(port):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Pico serial port {port} did not appear within {self.timeout_s}s")
            time.sleep(0.05)

    def _read_serial_once(
        self,
        ser,
    ) -> str:
        last_line = ""
        start_time_s = time.time()
        time_passed_s = 0
        while True:
            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if line.startswith("{"):
                    last_line = line
                elif line:
                    self.logger.warning("Pico firmware: %s", line)
            except serial.SerialException:
                break
            if time_passed_s > self.timeout_s:
                break
            time_passed_s = time.time() - start_time_s

        return last_line

    def run_command(self, command: str) -> str:
        return ""
