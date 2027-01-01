use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const ROWS: u16 = 50;
const COLS: u16 = 200;

pub fn terminal() -> vt100::Parser {
    vt100::Parser::new(ROWS.try_into().unwrap(), COLS.try_into().unwrap(), 0)
}

pub struct PtyPair {
    pub master: File,
    pub slave: File,
}

pub fn open_pty(rows: u16, cols: u16) -> io::Result<PtyPair> {
    #[cfg(target_os = "linux")]
    let (master, slave_path) = open_pty_linux()?;

    #[cfg(target_os = "macos")]
    let (master, slave_path) = open_pty_macos()?;

    let slave = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOCTTY)
        .open(&slave_path)?;

    let winsize = libc::winsize {
        ws_row: rows,
        ws_col: cols,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    unsafe {
        libc::ioctl(slave.as_raw_fd(), libc::TIOCSWINSZ as _, &winsize);
    }
    Ok(PtyPair { master, slave })
}

#[cfg(target_os = "linux")]
fn open_pty_linux() -> io::Result<(File, String)> {
    let master = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOCTTY)
        .open("/dev/ptmx")?;
    let fd = master.as_raw_fd();
    let unlock: libc::c_int = 0;
    if unsafe { libc::ioctl(fd, libc::TIOCSPTLCK as _, &unlock) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let mut ptn: libc::c_uint = 0;
    if unsafe { libc::ioctl(fd, libc::TIOCGPTN as _, &mut ptn) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((master, format!("/dev/pts/{ptn}")))
}

#[cfg(target_os = "macos")]
fn open_pty_macos() -> io::Result<(File, String)> {
    use std::ffi::CStr;
    use std::os::fd::FromRawFd;

    let raw_fd = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let master = unsafe { File::from_raw_fd(raw_fd) };
    if unsafe { libc::grantpt(raw_fd) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if unsafe { libc::unlockpt(raw_fd) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let name_ptr = unsafe { libc::ptsname(raw_fd) };
    if name_ptr.is_null() {
        return Err(io::Error::last_os_error());
    }
    let name = unsafe { CStr::from_ptr(name_ptr) }
        .to_string_lossy()
        .into_owned();
    Ok((master, name))
}

pub fn spawn_in_pty(
    binary: &Path,
    args: &[String],
    env: &[(String, String)],
    workdir: Option<&Path>,
) -> io::Result<(File, Child)> {
    let pair = open_pty(ROWS, COLS)?;
    let slave_stdin = pair.slave.try_clone()?;
    let slave_stdout = pair.slave.try_clone()?;
    let slave_stderr = pair.slave;
    let slave_raw: RawFd = slave_stdin.as_raw_fd();

    let mut cmd = Command::new(binary);
    cmd.args(args);
    cmd.env_clear();
    for (key, val) in env {
        cmd.env(key, val);
    }
    if let Some(dir) = workdir {
        cmd.current_dir(dir);
    }
    cmd.stdin(Stdio::from(slave_stdin));
    cmd.stdout(Stdio::from(slave_stdout));
    cmd.stderr(Stdio::from(slave_stderr));

    unsafe {
        cmd.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::ioctl(slave_raw, libc::TIOCSCTTY as _, 0 as libc::c_int) < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let child = cmd.spawn()?;
    Ok((pair.master, child))
}

pub fn terminate_process_group(child: &mut Child, grace: Duration) {
    let pid = child.id() as libc::pid_t;
    if child.try_wait().ok().flatten().is_some() {
        return;
    }
    unsafe {
        libc::kill(-pid, libc::SIGTERM);
        libc::kill(pid, libc::SIGTERM);
    }
    let deadline = Instant::now() + grace;
    while Instant::now() < deadline {
        if child.try_wait().ok().flatten().is_some() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    unsafe {
        libc::kill(-pid, libc::SIGKILL);
        libc::kill(pid, libc::SIGKILL);
    }
    let _ = child.wait();
}
