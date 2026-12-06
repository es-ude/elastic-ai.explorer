library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ${layer_name} is
    port (
        clock, enable : in std_logic;
        x : in std_logic_vector(${data_width}-1 downto 0);
        y : out std_logic_vector(${data_width}-1 downto 0)
    );
end entity;

architecture rtl of ${layer_name} is
begin
    process(all)
        variable input : integer;
        variable output : integer;
    begin
        input := to_integer(signed(x));
        if enable = '0' or input <= -3 * ${scale} then
            output := 0;
        elsif input >= 3 * ${scale} then
            output := ${scale};
        else
            output := (input * ${slope}) / ${scale} + ${intercept};
        end if;
        y <= std_logic_vector(to_signed(output, y'length));
    end process;
end architecture;
