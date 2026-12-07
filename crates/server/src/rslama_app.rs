#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::io::Cursor;
use std::process::{Command, Stdio};
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    window::{Icon, WindowBuilder},
};
use tray_icon::{
    menu::{Menu, MenuEvent, MenuItem},
    Icon as TrayIconImg, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent,
};
use wry::WebViewBuilder;

const LOGO_PNG: &[u8] = include_bytes!("rslama_logo.png");

const SPLASH_HTML: &str = r#"<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    height: 100%; width: 100%; background: #000000; color: #f3f3f3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    user-select: none; overflow: hidden;
  }
  .ring {
    width: 44px; height: 44px; border-radius: 50%;
    border: 3px solid rgba(249,115,22,0.18);
    border-top-color: #f97316;
    animation: spin 0.85s linear infinite;
    margin-bottom: 20px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .brand { font-size: 26px; font-weight: 700; letter-spacing: -0.03em; color: #ffffff; margin-bottom: 8px; }
  .sub { font-size: 13.5px; color: #8e8e8e; }
</style>
</head>
<body>
  <div class="ring"></div>
  <div class="brand">rslama</div>
  <div class="sub">Starting local AI engine...</div>
</body>
</html>"#;

enum UserEvent {
    TrayMenu(MenuEvent),
    TrayClick(TrayIconEvent),
    ServerReady,
    Ipc(String),
}

fn decode_logo_rgba() -> Option<(Vec<u8>, u32, u32)> {
    let decoder = png::Decoder::new(Cursor::new(LOGO_PNG));
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..info.buffer_size()].to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for chunk in buf[..info.buffer_size()].chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        _ => return None,
    };
    Some((rgba, info.width, info.height))
}

fn is_server_up() -> bool {
    let addr: std::net::SocketAddr = "127.0.0.1:8080".parse().unwrap();
    std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(250)).is_ok()
}

fn spawn_and_wait_server() {
    if is_server_up() {
        return;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let server_exe = dir.join("llama-rs.exe");
            let local_app = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
            let default_model = std::path::PathBuf::from(local_app)
                .join("rslama")
                .join("models")
                .join("Next-3-Pro-Q2_K.gguf");
            if server_exe.exists() && default_model.exists() {
                let mut cmd = Command::new(server_exe);
                cmd.args([
                    "serve",
                    "--model",
                    default_model.to_str().unwrap_or(""),
                    "--gpu-layers",
                    "99",
                    "--ctx",
                    "16384",
                    "--kv-profile",
                    "ultra",
                    "--draft-max",
                    "0",
                    "--claude",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null());
                #[cfg(target_os = "windows")]
                {
                    use std::os::windows::process::CommandExt;
                    cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
                }
                let _ = cmd.spawn();
            }
        }
    }
    // Poll until local engine is actually ready (up to 60s for large models)
    for _ in 0..200 {
        if is_server_up() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
}

fn stop_background_servers() {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        for proc_name in ["llama-rs.exe", "llama-server.exe"] {
            let _ = Command::new("taskkill")
                .args(["/F", "/IM", proc_name])
                .creation_flags(0x08000000)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
        }
    }
}

fn main() {
    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy_menu = event_loop.create_proxy();
    MenuEvent::set_event_handler(Some(move |event| {
        let _ = proxy_menu.send_event(UserEvent::TrayMenu(event));
    }));
    let proxy_tray = event_loop.create_proxy();
    TrayIconEvent::set_event_handler(Some(move |event| {
        let _ = proxy_tray.send_event(UserEvent::TrayClick(event));
    }));

    let logo_rgba = decode_logo_rgba();
    let mut wb = WindowBuilder::new()
        .with_title("rslama")
        .with_decorations(false)
        .with_inner_size(LogicalSize::new(1280.0, 820.0));
    if let Some((ref rgba, w, h)) = logo_rgba {
        if let Ok(icon) = Icon::from_rgba(rgba.clone(), w, h) {
            wb = wb.with_window_icon(Some(icon));
        }
    }
    let window = wb.build(&event_loop).expect("Failed to create rslama window");

    let already_up = is_server_up();
    let proxy_ipc = event_loop.create_proxy();
    let webview = if already_up {
        WebViewBuilder::new()
            .with_ipc_handler(move |req| {
                let _ = proxy_ipc.send_event(UserEvent::Ipc(req.body().to_string()));
            })
            .with_url("http://127.0.0.1:8080")
            .build(&window)
            .expect("Failed to create WebView2")
    } else {
        let proxy_ready = event_loop.create_proxy();
        std::thread::spawn(move || {
            spawn_and_wait_server();
            let _ = proxy_ready.send_event(UserEvent::ServerReady);
        });
        WebViewBuilder::new()
            .with_ipc_handler(move |req| {
                let _ = proxy_ipc.send_event(UserEvent::Ipc(req.body().to_string()));
            })
            .with_html(SPLASH_HTML)
            .build(&window)
            .expect("Failed to create WebView2")
    };

    // Build System Tray icon & menu
    let tray_menu = Menu::new();
    let item_open = MenuItem::new("Open rslama", true, None);
    let item_quit = MenuItem::new("Stop Server & Quit", true, None);
    let _ = tray_menu.append(&item_open);
    let _ = tray_menu.append(&item_quit);
    let open_id = item_open.id().clone();
    let quit_id = item_quit.id().clone();

    let _tray_icon = logo_rgba.as_ref().and_then(|(rgba, w, h)| {
        let icon = TrayIconImg::from_rgba(rgba.clone(), *w, *h).ok()?;
        TrayIconBuilder::new()
            .with_menu(Box::new(tray_menu))
            .with_menu_on_left_click(false)
            .with_tooltip("rslama — Local AI Server Running")
            .with_icon(icon)
            .build()
            .ok()
    });

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                window.set_visible(false);
            }
            Event::UserEvent(UserEvent::ServerReady) => {
                let _ = webview.load_url("http://127.0.0.1:8080");
            }
            Event::UserEvent(UserEvent::Ipc(msg)) => match msg.as_str() {
                "win:drag" => {
                    let _ = window.drag_window();
                }
                "win:min" => window.set_minimized(true),
                "win:max" => window.set_maximized(!window.is_maximized()),
                "win:close" => window.set_visible(false),
                _ => {}
            },
            Event::UserEvent(UserEvent::TrayMenu(ev)) => {
                if ev.id == open_id {
                    window.set_visible(true);
                    window.set_focus();
                } else if ev.id == quit_id {
                    stop_background_servers();
                    *control_flow = ControlFlow::Exit;
                }
            }
            Event::UserEvent(UserEvent::TrayClick(TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            })) => {
                window.set_visible(true);
                window.set_focus();
            }
            _ => {}
        }
    });
}
