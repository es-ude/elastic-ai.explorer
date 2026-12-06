library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ${name} is
    port (
        clock, enable : in std_logic;
        x : in std_logic_vector(${input_data_width}-1 downto 0);
        y : out std_logic_vector(${output_data_width}-1 downto 0)
    );
end entity;

architecture rtl of ${name} is
    signal signed_x : signed(x'range);
    signal signed_y : signed(y'range);
begin
    signed_x <= signed(x);
    y <= std_logic_vector(signed_y);
    process(signed_x)
    begin
        ${process_content}
    end process;
end architecture;
