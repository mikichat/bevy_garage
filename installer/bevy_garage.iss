; Bevy Garage 윈도우 설치 파일 정의 (사용자별 설치, 64비트 전용, 한국어 화면, 제거 시 사용자 데이터 삭제)
; Build with installer\build.sh, which stages files into target\dist\BevyGarage first.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#define AppName "Bevy Garage"
#define AppExe "BevyGarage.exe"
#define StageDir "..\target\dist\BevyGarage"

[Setup]
; Fixed GUID: an installed copy with the same AppId is upgraded in place.
AppId={{7636297A-9AD6-4992-A531-9F3610C6037B}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppName}
VersionInfoVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\BevyGarage
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; An upgrade reuses the previous install folder and desktop shortcut choice by default.
UsePreviousAppDir=yes
UsePreviousTasks=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\target\dist
OutputBaseFilename=BevyGarage-Setup-{#AppVersion}
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"

[CustomMessages]
korean.GameRunning=Bevy Garage가 실행 중입니다. 게임을 닫은 뒤 설치 파일을 다시 실행해 주세요.
korean.GameRunningUninstall=Bevy Garage가 실행 중입니다. 게임을 닫은 뒤 다시 제거해 주세요.

[Tasks]
Name: "desktopicon"; Description: "바탕 화면에 바로가기 만들기"; GroupDescription: "추가 아이콘"; Flags: unchecked

[Files]
Source: "{#StageDir}\{#AppExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\assets\*"; DestDir: "{app}\assets"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\LICENSE-MIT"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE-APACHE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\CREDITS.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\FONTS-LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\THIRD_PARTY.txt"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; Remove assets from an older version so that no stale files remain after an upgrade.
Type: filesandordirs; Name: "{app}\assets"

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
; A silent install started with /RELAUNCH=1 opens the game again once it has finished.
Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Flags: nowait runasoriginaluser; Check: ShouldRelaunchAfterInstall

[UninstallDelete]
; Nickname and logs live in the user's local app data folder.
Type: filesandordirs; Name: "{localappdata}\BevyGarage"

[Code]
// Milliseconds since boot, for the bounded wait in InitializeSetup.
function GetTickCountMs(): Cardinal;
  external 'GetTickCount@kernel32.dll stdcall';

// True when BevyGarage.exe is running for any user (tasklist finds the image name).
// The System32 copies are used, so a PATH that holds another find.exe does not matter.
function GameIsRunning(): Boolean;
var
  ResultCode: Integer;
begin
  Result := Exec(ExpandConstant('{cmd}'),
    ExpandConstant('/c {sys}\tasklist.exe /FI "IMAGENAME eq {#AppExe}" /NH | {sys}\find.exe /I "{#AppExe}" >nul'),
    '', SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0);
end;

// True when the update button started Setup with /RELAUNCH=1.
function RelaunchRequested(): Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;

// A silent install with /RELAUNCH=1 starts the game once the install is complete.
function ShouldRelaunchAfterInstall(): Boolean;
begin
  Result := WizardSilent() and RelaunchRequested();
end;

function InitializeSetup(): Boolean;
var
  StartedAt: Cardinal;
  StillRunning: Boolean;
begin
  StillRunning := GameIsRunning();
  // With /RELAUNCH=1, wait up to 20 seconds for the old game to exit (every 0.5 s).
  if RelaunchRequested() and StillRunning then
  begin
    StartedAt := GetTickCountMs();
    while (GetTickCountMs() - StartedAt) < 20000 do
    begin
      Sleep(500);
      if (GetTickCountMs() - StartedAt) >= 20000 then
        Break;
      StillRunning := GameIsRunning();
      if not StillRunning then
        Break;
    end;
  end;
  Result := not StillRunning;
  // Silent installs get only the exit code, so no dialog blocks them.
  if (not Result) and (not WizardSilent()) then
    MsgBox(ExpandConstant('{cm:GameRunning}'), mbError, MB_OK);
end;

function InitializeUninstall(): Boolean;
begin
  Result := not GameIsRunning();
  if (not Result) and (not UninstallSilent()) then
    MsgBox(ExpandConstant('{cm:GameRunningUninstall}'), mbError, MB_OK);
end;
